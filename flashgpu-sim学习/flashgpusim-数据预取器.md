# 在 FlashGPU-Sim 上实现 SM 内数据预取器

代码以 `flashgpu-sim/src` 为准，容量和延迟以 [`configs/SM90_H100/gpgpusim.config`](flashgpu-sim/src/configs/SM90_H100/gpgpusim.config) 为准。数据预取挂在每个 SM 的 `ldst_unit` 上，复用 L1D 已有的 `access()`、miss 队列和填回口。代码里没有单独的数据预取端口，也不要绕过 L1D 直接调用 L2。H100 有 132 个 SM，每个 cluster 一个 SM。

H100 的 L1D 和 L2 都是 sector cache。`SECTOR_SIZE` 为 32 字节，`SECTOR_CHUNCK_SIZE` 为 4，一行 128 字节。`access()` 一次接受一个 sector：`data_cache::access()` 要求 `mf->get_data_size() <= get_atom_sz()`，sector cache 的 atom 就是 32 字节。预取一整行就是四个 sector 请求，每拍最多发出其中一个。

## 挂接位置

一个 SM 是 [`shader.h`](flashgpu-sim/src/src/gpgpu-sim/shader.h) 里的 `shader_core_ctx`。全局 load/store 进入同文件的 `ldst_unit`，L1 数据 cache 是它的成员 `m_L1D`，类型为 `l1_cache`。

`m_L1D` 在 [`shader.cc`](flashgpu-sim/src/src/gpgpu-sim/shader.cc) 的 `ldst_unit` 构造函数里创建，下端接到这个 SM 的 `m_icnt`。`ldst_unit::cycle()` 每个 SM 周期调用一次（H100 的 `-gpgpu_mem_unit_ports` 用默认值 1）。一次调用内部的顺序是：

1. `writeback()` 取走已经填好的 L1D 请求。
2. 处理 `m_response_fifo`。进入 L1D 的返回包在 `fill_port_free()` 为真时调用 `m_L1D->fill()`。
3. `m_L1D->cycle()` 从 miss 队列送出一个请求。交叉开关的注入缓冲有空位时，`shader_memory_interface::push()` 把包交给 cluster。H100 的 `-network_mode 2` 使用片上交叉开关，不使用 BookSim。
4. `L1_latency_queue_cycle()` 对每个 bank 的队头调用 `m_L1D->access()`。`RESERVATION_FAIL` 时请求留在队头，下一拍重试。
5. `memory_cycle()` 把正在执行的访存指令送进 bank 延迟队列。每个空闲 bank 的尾槽可以接收一个请求，一拍最多 `l1_banks`（4）个。尾槽被占则记 `BK_CONF` 并停止；队列里还有请求且没有 `BK_CONF` 时记 `COAL_STALL`。

预取器每个 SM 一份。第 5 步里成功写入延迟队列的全局读，把它的 sector 地址交给预取器。预取在第 5 步之后、这次 `ldst_unit::cycle()` 返回之前发出，这样本拍的 `RESERVATION_FAIL` 和 `BK_CONF` 都已经产生，需求访问也已经先调用过 `access()`。任一 bank 队头返回 `RESERVATION_FAIL`，或 `memory_cycle()` 返回 `BK_CONF` 时，这一拍不再发预取。`COAL_STALL` 只表示这条指令还有没送出的 sector，不禁止预取。

预取直接调用 `m_L1D->access()`，不进入 `l1_latency_queue`。它不占 bank 尾槽，也不等待 39 拍。同一拍注入的需求访问仍要走完 bank 队列才碰到 tag。

L1D 的结构与每拍行为见 [L1D架构](flashgpusim-L1D架构.md)。

## 需求访问的数据流

1. 指令发射时，PTX 路径由 [`ptx_shader_adapter.cc`](flashgpu-sim/src/src/gpgpu-sim/flash/frontend/ptx_shader_adapter.cc) 调用 `warp_inst_t::generate_mem_accesses()`；SASS 路径由 [`shader_adapter.cc`](flashgpu-sim/src/src/gpgpu-sim/flash/sass/timing/shader_adapter.cc) 调用同一函数。函数在 [`abstract_hardware_model.cc`](flashgpu-sim/src/src/abstract_hardware_model.cc)。H100 的 `-gpgpu_coalesce_arch 90` 走 `memory_coalescing_arch()`，把各 lane 合成 32 字节 sector，放进 `warp_inst_t::accessq`。全局读的类型是 `GLOBAL_ACC_R`，sector mask 标出它在 128 字节行内的那一位。
2. 指令进入 `ldst_unit` 后，`memory_cycle()` 从 `accessq` 尾部取出访问，经 `shader_core_mem_fetch_allocator` 做成 `mem_fetch`。`CACHE_GLOBAL` 或 `gmem_skip_L1D` 的访问不进 L1D，直接 `m_icnt->push()`。其余全局读在目标 bank 尾槽为空时放入 `l1_latency_queue`，并弹出 `accessq`。预取只训练这些成功进入 L1D 延迟队列的 `GLOBAL_ACC_R`。local 和参数访问也走这条函数，类型不是 `GLOBAL_ACC_R`。
3. 39 拍之后，`L1_latency_queue_cycle()` 调用 `m_L1D->access()`。`HIT` 则减少这条指令的 pending write，必要时释放记分板，并删除 `mem_fetch`。`MISS` 则请求留在 L1D：新 miss 在 miss 队列，已有 miss 则只挂在 MSHR 上。`RESERVATION_FAIL` 则请求留在 bank 队头。这条路径不把 `RESERVATION_FAIL` 改写成 `BK_CONF`；那种改写只存在于 `l1_latency == 0` 时使用的 `process_cache_access()`。
4. `m_L1D->cycle()` 调用 `advance_miss_queue()`，每拍至多向下送出一个 miss。
5. `gpgpu_sim::cycle()` 在 L2 时钟域把包从交叉开关取出，`memory_sub_partition::push()` 进入对应 sub-partition。`cache_cycle()` 访问该份 `l2_cache`。命中进入返回队列；miss 经 `m_L2_dram_queue` 到 DRAM，返回后再填入 L2。
6. 返回包经交叉开关回到 SM。`shader_core_ctx::accept_ldst_unit_response()` 调用 `ldst_unit::fill()`，包进入 `m_response_fifo`。
7. 下一拍 `ldst_unit::cycle()` 确认 `m_L1D->fill_port_free()` 后调用 `m_L1D->fill()`。对应 sector 写入 L1D，MSHR 里等待这个 sector 的原请求变为 `access_ready()`。
8. `writeback()` 的 client 4 执行 `m_L1D->next_access()`，把包上挂的指令当作 load 完成：减少 pending write 并释放记分板。client 编号在 `ldst_unit::init()` 里固定为 5 个：shared、texture、constant、绕过 L1D 的 global/local、L1D。

## 预取信息

观察点是 `process_memory_access_queue_l1cache()` 成功把请求放入 `l1_latency_queue` 的那个 `mem_fetch`。此时 `accessq` 已经弹出这一项。可用的信息：

- `get_addr()`、`get_size()`：sector 对齐的地址和 32 字节长度。行地址是 `addr & ~(m_L1D_config.get_line_sz() - 1)`，H100 上 128 字节对齐。
- `get_access_sector_mask()`：这一 sector 在该行内的位置，四位里只有一位为 1。
- `get_type()`：只对 `GLOBAL_ACC_R` 产生预取。
- `inst.warp_id()`、`inst.pc`：区分流，或在 warp 切换时让出预取上下文。
- `inst.space`：shared、constant、texture 不走这条 L1D 路径。

`accessq` 里已经是 32 字节事务。lane 原始地址在 `generate_mem_accesses()` 之前的 per-thread 记录中；预取使用这里的 sector 地址即可。

## 预取接口

每个待发 sector 构造一个 `GLOBAL_ACC_R` 的 `mem_fetch`：地址 32 字节对齐，大小 `SECTOR_SIZE`，sector mask 只置该 sector 在行内的那一位，byte mask 覆盖这 32 字节。用 `shader_core_mem_fetch_allocator` 中传入 `sector_mask`、且 `mem_fetch` 的指令指针为 `NULL` 的那个 `alloc`。默认构造的 `warp_inst_t` 是空指令。给这个包加上数据预取标记。指令预取已经占用 `mem_fetch::set_instruction_prefetch()`，数据预取使用单独的标记。

然后调用 `m_L1D->access(addr, mf, cycle, events)`：

- `HIT`：该 sector 已在 L1D，删除 `mf`。
- `MISS`：`mf` 已交给 MSHR。新 miss 还会进入 miss 队列；合并进已有 MSHR 时不会再向下发送一份。两种情况都不要删除 `mf`。
- `RESERVATION_FAIL`：保留 `mf`，下一次允许预取的拍重试。

去 L2 之后预取器不再处理这个包。`m_L1D->cycle()`、交叉开关、L2 和 DRAM 使用与需求 miss 相同的路径。预取流量占用同一条 miss 队列、交叉开关注入缓冲、L2 入口和 MSHR。一行的四个 sector 分四拍发出，每拍一个 `access()`。

填回 L1：返回包同样进入 `m_response_fifo`，由 `m_L1D->fill()` 写入对应 sector。等待该 sector 的 `mem_fetch`，包括合并进来的预取包，会出现在 `m_L1D->access_ready()`。

`writeback()` client 4 在 `m_next_wb = mf->get_inst()` 之前检查数据预取标记。见到标记就删除包，不写入 `m_next_wb`，也不把这次算进 `serviced_client`。空指令不会走进记分板释放，因为释放代码包在 `!m_next_wb.empty()` 里；若先赋给 `m_next_wb`，client 4 仍会占用一轮写回仲裁。包上若拷贝了需求 load，填回会减那条指令的 pending write 并释放记分板。预取也不要放进 `l1_latency_queue`：那条路径在 `HIT` 时调用 `get_inst().is_load()`，空指令会触发断言，非空的需求指令则会提前完成 load。

反压使用本拍需求访问的 `RESERVATION_FAIL`、`BK_CONF`，以及预取自己的 `access()` 返回值、miss 队列和交叉开关注入缓冲的 `full()`。不为预取增加新的下行端口，也不把 `data_port_free()` 当作 L1D 的准入条件。

建议的接入顺序：

1. 在 `ldst_unit` 中保存每个 SM 的预取器。
2. `process_memory_access_queue_l1cache()` 成功接受一次 `GLOBAL_ACC_R` 后，把该 sector 地址交给预取器。
3. `L1_latency_queue_cycle()` 记录本拍是否出现 `RESERVATION_FAIL`。`memory_cycle()` 记录本拍是否出现 `BK_CONF`。
4. 两者都没有时，在 `memory_cycle()` 返回后对一个 sector 调用 `m_L1D->access()`。`mem_fetch` 带数据预取标记和空指令。
5. `writeback()` client 4 见到标记后删除包，L1D 中的 sector 保留。
