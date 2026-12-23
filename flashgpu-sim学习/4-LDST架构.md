# LD/ST Unit 架构

本文描述 FlashGPU-Sim 在 `SM90_H100` 和 `SM90_H100_SASS_FRONTEND` 配置下的 LD/ST unit。源码以 `flashgpu-sim/src` 为准。

LD/ST unit 是每个 SM 里负责普通访存的后端。scheduler 把一条 warp 的 load/store 交给它之后，它按地址空间把请求送到 shared memory、常量通路、纹理 cache 或 L1D/互连，并在数据就绪后写回寄存器。

## 1. 在 SM 中的位置

每个 SM 只有一个 LD/ST unit。H100 每个 SM 有 4 个 scheduler，它们都可以把访存指令送进同一条 MEM 收集通路，后端共用这一个单元。

进入这里的指令是普通 load/store、`membar`、`ldmatrix` 和 `stmatrix`。

其他指令，如 TMA、`cp.async`、tensormap 走各自的功能单元。

一条访存指令到达 LD/ST unit 之前，已经做完两件事：

1. 功能模拟算出各 lane 的地址，并把它们合并成访问请求。
2. operand collector 读出地址等源寄存器。

所以 LD/ST unit 看到的是一条已经带好访问队列的 warp 指令。它负责的是时序：什么时候把请求送出去、等多久、什么时候写回、什么时候允许这个 warp 继续往下走。

每个 SM 周期，这个单元完整运转一次。

源码位置见 `src/gpgpu-sim/shader.cc:804`、`:2610`、`:2670`、`:3356`、`:4236`、`:6865`，以及 `configs/SM90_H100/gpgpusim.config:46`、`:127`。

## 2. 硬件结构

```text
scheduler × 4
    │
    ▼
MEM 操作数收集  ──►  服务口（一次只服务 1 条 warp 指令）
                         │
          ┌──────────────┼──────────────┬──────────────┐
          ▼              ▼              ▼              ▼
     shared memory    常量通路      纹理 cache     L1D / 互连
          │                                            │
          ▼                                            ▼
   29 拍 shared 流水线                    4 条 bank 延迟流水线（各 39 拍）
          │                                            │
          │                                            ▼
          │                                          L1D
          │                                            │
          └──────────────► 写回仲裁 ◄──── 响应 FIFO ◄── 互连返回
                              │
                              ▼
                           寄存器堆
```

各块的职责如下。

**服务口。** 同一时刻只服务一条 warp 指令。这条指令的访问请求没有送完之前，服务口一直被它占着。H100 默认没有额外的 LDSM 排队，所以下一条访存指令要等服务口空出来才能进来。SASS 配置可以在 scheduler 侧限制 MIO 指令和 `ldmatrix` 的准入间隔；指令进入 LD/ST unit 之后，后端仍是同一个服务模型。

**Shared memory 通路。** 32 个 bank。访问先按 bank 冲突占用若干拍，再向 SM 内的 shared 字节带宽申请服务。load 随后进入一条 29 拍的固定延迟流水线。

**L1D 及其 bank 流水线。** L1D 有 4 个 bank，按 32 B 交错。每个 bank 前面有一条 39 拍的延迟流水线。请求先在流水线里走完这 39 拍，队头才真正查 L1D。每拍最多向 4 个 bank 各送进 1 笔请求。

**常量通路和纹理 cache。** 单元里仍有这两块。H100 把常量访问配成完美命中。纹理 cache 是遗留路径；现代不经过 L1D 的只读 load 走 L1D。三者的内部结构见第 6 节。

**响应 FIFO。** 从互连回到这个 SM 的访存响应先进入这里。H100 默认深度为 2。FIFO 满时，cluster 停止再向这个 SM 送响应。

**写回口。** 有一个写回暂存槽。每拍最多向寄存器堆提交 1 条结果。shared load、纹理结果、常量结果、绕过 L1D 的返回、L1D 缺失返回，都要经过这个口，并按轮转方式排队。

**完成计数和 scoreboard。** load 发射时占住目的寄存器。一条 warp load 可能拆成多笔访问，要等这些访问都完成后，才释放对应寄存器，这个 warp 才能发射依赖该结果的后续指令。

**互连出口。** L1D 缺失、write-through 写、以及绕过 L1D 的访问，都从这里离开 SM，去往 L2。

源码位置见 `src/gpgpu-sim/shader.h:1970`、`:2067`，`src/gpgpu-sim/shader.cc:5417`、`:5460`，`configs/SM90_H100/gpgpusim.config:144`、`:159`，以及 `src/gpgpu-sim/gpu-sim.cc:647`。

## 3. 访问如何变成请求

LD/ST unit 处理的基本单位是 warp，再往下是合并后的请求。

- **Global / local。** 活跃 lane 的地址按 32 B 一段合并。同一段里的多个 lane 合成一笔请求。地址分散时，一条 warp 指令会变成多笔 32 B 请求。跨 128 B 边界的访问会拆开。
- **Constant / texture。** 分别按 64 B 行和 128 B 行合并。同一 warp 里落到同一行的 lane 合成一笔请求。
- **Shared。** 访问队列保持为空。模拟器根据 32 个 bank 上的冲突，算出这条指令要占用服务口多少拍。`ldmatrix` 至少占 4 拍。

一条 warp 指令如果拆出了多笔请求，这些请求要按顺序送出。送不完，服务口就不能接待下一条指令。`membar` 不生成访问请求。

源码位置见 `src/abstract_hardware_model.cc:293`、`:341`、`:535`、`:543`、`:588`。

## 4. 一个周期里发生什么

每个 SM 周期，LD/ST unit 按固定顺序做这些事。后面的步骤看到的是前面步骤已经更新过的状态。

1. **写回。** 先把已经暂存的结果写入寄存器堆。写成功后，从 5 个来源里按轮转选出下一个结果，放进暂存槽，留给后续周期。
2. **推进 shared 流水线。** 已经离开服务口的 shared load，在 29 拍流水线里向前走一格。
3. **收响应。** 看响应 FIFO 的队头。队头可能是 L1D 读返回、纹理返回、常量返回、绕过 L1D 的读返回，或 store 的写确认。H100 每拍只处理一个队头。
4. **推进 cache。** 纹理 cache、常量 cache、L1D 各自向前走。L1D 若有已经排好的下层请求，就尝试送进互连。
5. **查 L1D。** 4 个 bank 各自用队头那笔已经走完 39 拍的请求去查 L1D，然后整条 bank 流水线向前移一格。
6. **服务当前指令。** 按这条指令的地址空间，把它的请求送进 shared、常量、纹理或 L1D/互连。送不进去就停在服务口，下一拍再试。
7. **指令离开服务口。** 请求都送完后：shared load 进入 29 拍流水线；其他 load 可以离开服务口，但寄存器要等数据真正回来才释放；store 在服务口完成发送即可离开。

这个顺序有两个直接后果：

- 本拍刚送进 L1D bank 尾部的请求，要再等 39 拍才会被查询。
- 本拍 L1D 新产生的下层请求，要等到下一拍才有机会从 miss 队列送进互连。

源码位置见 `src/gpgpu-sim/shader.cc:5777`、`:5908`、`:5919`。

## 5. Global / local 路径

H100 上普通 global 访问走 L1D。只有指令明确要求绕过 L1D，或 L1D 被关掉时，请求才直接进入互连。

走 L1D 时：

1. 服务口每拍最多送出 4 笔请求，每个 bank 最多 1 笔。
2. 某笔请求对应的 bank 尾部已被占用，本拍就停，这笔和后面的请求留在当前指令里。
3. 请求进入该 bank 的 39 拍流水线。
4. 39 拍后，bank 队头查 L1D。

查 L1D 的结果分三种：

- **Load 命中。** 这笔访问完成。若这是该目的寄存器的最后一笔访问，立刻释放 scoreboard。4 个 bank 可以在同一拍各自完成命中。这条路径不经过那个每拍只能写回 1 条的共享写回口。
- **Load 缺失，或数据还在路上。** 请求交给 L1D 的缺失跟踪表。能合并的后续读挂到同一笔下层请求上。表满、合并满、没有可分配的 cache 行、或出站队列满时，请求留在 bank 队头，下一拍重试。
- **Store。** H100 的 L1D 是 write-through。store 更新 L1D 状态，同时向下层发送写请求。写确认稍后从响应 FIFO 回来。store 缺失时按写分配处理，这次 store 本身不单独发取数请求。

绕过 L1D 时，H100 每拍只向互连注入 1 笔请求。互连入口满，当前指令就停在服务口。

源码位置见 `src/gpgpu-sim/shader.cc:4659`、`:4718`、`:4852`，`src/gpgpu-sim/gpu-cache.cc:67`，以及 `configs/SM90_H100/gpgpusim.config:147`。

## 6. Shared memory、常量通路和纹理 cache

一条 warp 访存指令进入 LD/ST unit 后，按地址空间走其中一条路：

| 通路 | 服务什么 | 数据在哪里 | H100 上实际怎么走 |
| --- | --- | --- | --- |
| Shared memory | 同一 CTA 内线程共享的片上存储 | SM 内部 | 按 bank 冲突占服务口，再走 29 拍流水线 |
| 常量通路 | 常量内存、内核参数 | 先看 SM 内的常量 cache，缺失再出 SM | 配置成完美命中，服务口直接视为完成 |
| 纹理 cache | 纹理空间的只读访问 | SM 内的只读 cache，缺失再出 SM | 遗留路径；现代 `.nc` load 走 L1D |

### 6.1 Shared memory

Shared memory 是 SM 内的片上 SRAM，给同一个线程块里的线程交换数据。访问它留在 SM 内。

H100 配置里，L1 和 shared memory 共用一块 256 KiB 的片上存储。Shared memory 上限约 228 KiB；每个 CTA 默认可用 48 KiB，kernel 声明后最多约 227 KiB。剩下的容量划给 L1D。

Shared memory 被分成 **32 个 bank**。每个 bank 一次提供一个 4 B 字。地址按字交错：`bank = (addr / 4) % 32`。相邻的 4 B 字落在相邻 bank 上。

```text
字地址  0  1  2 ... 31  32  33 ...
bank    0  1  2 ... 31   0   1 ...
```

LD/ST unit 这边和 shared memory 相关的硬件是：

```text
服务口
  │  先按 bank 冲突占用若干拍
  │  再申请 SM 内的 shared 字节带宽
  ▼
29 拍 shared load 流水线
  │
  ▼
写回口 → 寄存器堆
```

另外还有一块 SM 级的字节带宽仲裁器。LD/ST unit、TMA、跨 SM 的 DSM 访问共用它。H100 没有限制每拍字节数，但申请之后仍要再等一拍。每个 cluster 周期开始时，先给这份带宽做一次分配，再推进 SM。

Shared 访问的时序分三段。

**第一段：bank 冲突占用服务口。** 一条 warp 的 32 个 lane 同时访问。落到不同 bank 的访问可以一起完成；落到同一 bank、但不是同一个 4 B 字的访问必须串行。

H100 的 PTX 配置按整个 warp 一起统计：看每个 bank 上出现了多少个不同的字，取最大值，作为这条指令要占用服务口的拍数。

- 32 个 lane 访问 32 个不同 bank：1 拍
- 多个 lane 读同一个字：仍算 1 拍，相当于广播
- 多个 lane 访问同一 bank 的不同字：有几个不同的字，就占几拍

`ldmatrix` 至少占 4 拍。SASS 配置改用更细的物理事务模型：宽访问拆成 bank 宽度的事务，再按每拍能送出的 wavefront 数计算占用时间。普通 shared load 每拍最多 4 个 wavefront，`stmatrix` 每拍 1 个。

**第二段：申请字节带宽。** bank 冲突时间走完后，LD/ST unit 按“活跃 lane 数 × 每个 lane 的字节数”登记需求。本拍先登记，下一拍才能取到配额。配额不够就继续等。DSM 远程 shared 访问还要等 cluster 上该 warp 的远程操作结束。

**第三段：load 走固定延迟，store 在服务口结束。** Shared load 离开服务口后，进入 29 拍流水线，再经写回口把结果写入寄存器。Shared store 在服务口做完即可离开，并记下这次写何时对后续 barrier 可见。

源码位置见 `src/gpgpu-sim/shader.cc:4512`、`:5936`、`:5977`、`:7619`、`:8512`，`src/abstract_hardware_model.cc:341`，`src/abstract_hardware_model.h:249`，`src/gpgpu-sim/smem_service.h`，以及 `configs/SM90_H100/gpgpusim.config:142`、`:153`、`:159`。

### 6.2 常量通路

常量通路服务两类只读数据：常量内存，以及 kernel 的参数空间。每个 SM 有一份常量 cache，缺失后经互连去 L2。

H100 配置同时做了两件事：建好了这份 64 KiB 常量 cache，又打开了完美常量 cache。因此当前运行路径上，常量访问在服务口被直接视为命中。

常量 cache 的结构是：

| 项目 | 值 |
| --- | --- |
| 类型 | 普通 cache，按整行管理 |
| 容量 | 128 组 × 64 B × 8 路 = **64 KiB** |
| 替换 | LRU |
| 写策略 | 只读 |
| 分配 | 数据返回时再分配行 |
| MSHR | 2 项，每项最多合并 64 笔 |
| 出站队列 | 4 项 |

它是只读 cache。命中可以直接完成；缺失则进入 MSHR，再经出站队列送到互连。数据回来后填 cache，挂起的访问变成就绪，再经写回口写入寄存器。

关掉完美常量 cache 时，服务口每拍最多向常量 cache 提交一笔请求：

- **命中。** 这笔访问当场完成，对应目的寄存器的待完成计数减一。
- **缺失，或数据还在路上。** 请求被 cache 接收后离开访问队列。数据回来并写回寄存器后，这笔 load 才完成。
- **MSHR 满、合并满、出站队列满、或没有可分配的行。** 请求留在当前指令里，下一拍重试。服务口继续被这条指令占着。

常量 cache 的命中不走 L1D 那种 39 拍 bank 流水线。缺失返回后，结果要和 shared load、纹理结果、L1D 缺失返回一起竞争同一个写回口。

两份 H100 配置都打开了完美常量 cache。这时 LD/ST unit 不再查询上面那份 64 KiB cache：当前指令的常量访问队列被一次清空；若是 load，目的寄存器的待完成计数按访问笔数一次减完；计数归零后，指令在服务口直接完成，并释放 scoreboard。64 KiB 常量 cache 仍然存在，这条配置不让它产生缺失延迟。

源码位置见 `src/gpgpu-sim/shader.cc:4807`、`:5437`，`src/gpgpu-sim/gpu-cache.cc:1963`，`configs/SM90_H100/gpgpusim.config:182`，以及 `src/gpgpu-sim/gpu-cache.h:569`。

### 6.3 纹理 cache

纹理 cache 是每个 SM 上的只读 cache，服务纹理空间访问。它和 L1D 分开。H100 配置注明：这是遗留结构；现代程序里带 `.nc` 的只读 load 走 L1D。只要指令的地址空间是纹理空间，LD/ST unit 仍会把它送到纹理 cache。

纹理 cache 的结构是：

| 项目 | 值 |
| --- | --- |
| 类型 | 普通 cache，按整行管理 |
| 容量 | 4 组 × 128 B × 256 路 = **128 KiB** |
| 替换 | LRU |
| 写策略 | 只读 |
| 分配 | 缺失时立刻分配行 |
| fragment FIFO | 512 项，记录已接受的访问 |
| request FIFO | 8 项，等待送出的下层请求 |
| reorder buffer | 128 项，跟踪尚未返回的缺失 |
| result FIFO | 2 项，等待写回的结果 |

纹理 cache 内部是一条固定的流水：

```text
服务口提交请求
    │
    ▼
查 tag  ──命中──► fragment FIFO ──► result FIFO ──► 写回口
    │
    └──缺失──► 分配行，请求进入 request FIFO ──► 互连 / L2
                    │
                    ▼
              数据返回，填入 reorder buffer
                    │
                    ▼
              fragment FIFO 等到数据就绪
                    │
                    ▼
              result FIFO ──► 写回口
```

纹理 cache 接受一笔请求时，命中和缺失都先进入 fragment FIFO，之后再排队进入 result FIFO。接受条件是：fragment FIFO、request FIFO、reorder buffer 都还有空位。任一队列满，请求被拒绝，当前指令停在服务口。

接受之后：

- **命中。** 访问进入 fragment FIFO，标记为命中。后续周期里，只要 result FIFO 有空位，它就可以进入 result FIFO。
- **缺失。** cache 立刻占用目标行，把下层请求放进 request FIFO，并在 reorder buffer 里登记。数据从互连回来后，对应 reorder buffer 项变为就绪。fragment FIFO 的队头若是这笔缺失，要等 reorder buffer 队头就绪，才能进入 result FIFO。结果按缺失发出的顺序返回。

每个 LD/ST 周期，纹理 cache 自己推进一次：request FIFO 有空位且互连接得下时，送出一笔下层请求；fragment FIFO 队头已经就绪、且 result FIFO 有空位时，把结果送进 result FIFO。

LD/ST unit 的写回仲裁看到 result FIFO 非空时，取出一条结果，去竞争写回口。纹理 load 的目的寄存器要等到这次写回成功，待完成计数才减一。纹理 cache 的数据口和填充口在模型里始终视为空闲。真正限制吞吐的是上述几个 FIFO、reorder buffer，以及写回口每拍只能提交一条结果。

源码位置见 `src/gpgpu-sim/shader.cc:4840`、`:5437`、`:5709`，`src/gpgpu-sim/gpu-cache.cc:2185`、`:2227`、`:2267`，以及 `configs/SM90_H100/gpgpusim.config:179`。

## 7. 数据回来之后

互连返回的响应先进入响应 FIFO，再按类型分流：

- L1D 读返回：填 L1D，并把对应的缺失项标成就绪。
- 绕过 L1D 的读返回：准备写回寄存器。
- store 写确认：减少该 warp 尚未确认的写。
- 纹理 / 常量返回：填对应 cache。

L1D 缺失返回填完后，挂在该项上的各笔原始 load 会变成就绪请求。它们还要再经过写回口，真正写入寄存器后，才算这笔 load 完成。

写回口每拍只服务一个来源。五个来源轮流获得机会：shared 流水线出口、纹理结果、常量结果、绕过 L1D 的返回、L1D 缺失返回。寄存器堆的 bank 冲突时，暂存槽里的结果会继续占着，直到写成功。

源码位置见 `src/gpgpu-sim/shader.cc:4973`、`:4977`、`:5621`、`:5689`、`:5784`、`:7851`、`:9592`。

## 8. 指令何时完成

要分开看两件事：服务口何时能接下一条指令，以及这个 warp 何时能使用 load 的结果。

| 类型 | 服务口何时空出 | warp 何时能用结果 |
| --- | --- | --- |
| shared load | bank 冲突和字节服务结束后，且 29 拍流水线入口空闲 | 写回成功时 |
| shared store | 同上 | 服务口结束后更新 store 可见时间 |
| L1D load，全部命中 | 全部请求进入 bank 流水线 | 各 bank 队头命中，且该寄存器的访问计数归零 |
| L1D load，有缺失 | 全部请求被 L1D 接收 | 缺失数据写回寄存器之后 |
| 绕过 L1D 的 load | 全部请求注入互连 | 响应写回之后 |
| 常量 load（H100 完美 cache） | 访问队列被一次清空 | 待完成计数当场减完后释放 scoreboard |
| 纹理 load | 全部请求被纹理 cache 接收 | 结果经写回口写入寄存器之后 |
| global/local store | 全部请求被 L1D 或互连接收 | 写确认回来后，尚未确认的写减一 |
| `membar` | 进入服务口后即可离开 | 发射时已经记下 barrier 状态 |

因此，一条 L1D load 即使缺失，也可以在请求被 L1D 收下后让出服务口，让别的 warp 的访存指令进来。发出这条 load 的 warp 自己还要等 scoreboard 释放，才能执行依赖该结果的下一条指令。

源码位置见 `src/gpgpu-sim/shader.cc:5935`、`:5961`、`:5975`，以及 `src/gpgpu-sim/shader.cc:2886`。

## 9. 用几条指令把流程串起来

**一条普通 global load。** scheduler 发射后，各 lane 地址被合并成若干 32 B 请求，目的寄存器被占住。指令进入 LD/ST unit 后，请求按地址进入对应 bank 的 39 拍流水线。走完后查 L1D。全部命中，则计数归零并释放寄存器。有缺失，则请求出 SM 去 L2，数据回来后填 L1D，再经写回口写入寄存器，最后释放 scoreboard。

**一条 shared load。** 先按 bank 冲突占住服务口若干拍，再申请 shared 字节服务，然后进入 29 拍流水线，最后经写回口把结果写入寄存器。整条路径都在 SM 内完成。

**一条常量 load。** 在当前 H100 配置下，服务口直接清空访问队列并减完成计数，随后释放 scoreboard。

**一条纹理 load。** 请求进入纹理 cache 的 fragment FIFO。命中或缺失数据就绪后进入 result FIFO，再经写回口写入寄存器。
