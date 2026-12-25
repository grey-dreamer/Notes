# LD/ST Unit 架构

本文描述 FlashGPU-Sim 在 `SM90_H100` 和 `SM90_H100_SASS_FRONTEND` 两份配置下，一条访存指令从发射到完成要经过哪些部件。下文的数字取自模拟器配置，一拍指一个 SM 周期。源码以 `/home/yuyuanhao/flashgpu-sim/src` 下的 `1d780508` 为准。

每个 SM 有 4 个 scheduler，共用一个 LD/ST unit。4 个 scheduler 同一拍最多可以发出 4 条访存指令。指令各自读完操作数，到了 LD/ST unit 门口，还是要一条一条地进。

一条 warp 指令又可以拆成多笔请求。比如，一条 global load 拆成了 4 笔请求，只要这 4 笔都进了 L1D 的 bank 流水线，服务口就能接下一条指令。至于这条 load 的结果什么时候能用，还得看这 4 笔请求什么时候完成。

## 1. LD/ST unit 的整体硬件结构

普通 load/store、`membar`、`ldmatrix` 和 `stmatrix` 都走下面这条通路。TMA、`cp.async` 和 tensormap 走各自的功能单元。

![LD/ST unit 整体结构](./fig/4-LDST-architecture.png)

沿着这条路看，有三处容易混在一起。

- **scheduler 发射时**，模拟器就做了功能执行。普通 global load 的各 lane 地址已经算好，访问请求也已经合并好了。
- **operand collector 读寄存器时**，模拟器算的是读这些源操作数要占用哪些 bank、要等几拍。地址在前一步就有了。
- **LD/ST unit 接手后**，才按访存时序把请求送出去。前一条 load 还在等 L2 返回时，后面的指令可以继续用服务口。

源码位置见 `src/gpgpu-sim/shader.cc` 的 `issue_warp()`（2610、2670 行）、`execute()`（4236 行）和 `ldst_unit::issue()`（5531 行）。两种前端生成请求的位置分别见 `src/gpgpu-sim/flash/frontend/ptx_shader_adapter.cc:125` 和 `src/gpgpu-sim/flash/sass/timing/shader_adapter.cc:119`。

## 2. 各部件的结构和作用

### 2.1 取指、译码和指令缓冲

每个 warp 有自己的指令缓冲，里面有两个槽。取指把指令取回来，译码把指令放进对应 warp 的缓冲。两份配置里，每拍都跑 4 轮译码和取指。实际能放进去几条，还要看取回的指令和缓冲的状态。

scheduler 挑 warp 时，直接看缓冲里的下一条指令。这个 warp 的缓冲空了，就先看别的 warp。

### 2.2 Scoreboard

Scoreboard 记着每个 warp 里哪些寄存器还在等结果。拿下面两条指令来说。

```text
load  R8, [R2]
add   R9, R8, R3
```

第一条 load 发射时占住 R8。哪怕它的请求已经全送出去了，只要 R8 还没释放，第二条 add 就发不出去。换成一条和 R8 无关的指令，其他条件也都满足，就可以先发射。

这是普通 scoreboard 路径。带显式依赖控制的 SASS 指令按指令里记录的依赖检查，跳过普通 scoreboard 的冲突检查和目的寄存器预留。下文说“释放 scoreboard”时，指的是走普通 scoreboard 的指令。

### 2.3 四个 scheduler

每个 scheduler 管一部分 warp。两份配置都用 LRR，也就是在自己管理的 warp 里轮转挑选。4 个 scheduler 之间也轮转。比如这一拍从 0 开始，按 0、1、2、3 的顺序看，下一拍就从 1 开始。碰到 WGMMA 发射成功，这一拍的轮询会提前结束。

发出一条普通访存指令，要看这几件事。

1. 这个 warp 能继续执行，缓冲里的下一条指令有效。
2. 这条指令的寄存器依赖和其他等待条件都已满足。
3. 这个 scheduler 自己的 MEM 入口槽是空的。
4. 在 SASS 配置下，使用 MIO 队列的指令还要看本 scheduler 的队列有没有空位。队列深度为 1。`LDS`、`STS`、`LDSM` 和 `STSM` 要看这个队列，普通 `LDG`、`STG` 不用。同一个 scheduler 连续发射两条受此限制的 `ldmatrix`，至少要隔 4 拍。

每个 warp 每拍最多发射 1 条指令。一个 scheduler 这一拍选中一个 warp 并发射成功后，就结束这轮挑选。4 个 scheduler 都选中访存指令时，合起来最多发出 4 条。

源码位置见 `src/gpgpu-sim/shader.cc` 的 `decode()`、`fetch()`（1712、1751 行）、`mio_queue_can_issue()`（2356 行）、`issue()`（2920 行）和 `scheduler_unit::cycle()`（3164、3293、3355 行）。目的寄存器的预留见 2915 行。哪些指令使用 MIO 队列见 `src/gpgpu-sim/flash/sass/timing/timing_projection.cc:475–520`。SASS 的 MIO 配置见 `configs/SM90_H100_SASS_FRONTEND/gpgpusim.config` 第 59、65 行。

### 2.4 MEM 入口和出口

MEM 入口叫 `ID_OC_MEM`，出口叫 `OC_EX_MEM`。两边各有 4 个槽，每个槽只能放一条 warp 指令。

![MEM 通道](./fig/4-LDST-mem-path.png)

比如 scheduler 2 发出的 load，先放在入口 2。收集单元把它接走，入口 2 就空了，scheduler 2 可以再发一条。等第一条 load 读完操作数，它只能去出口 2。哪怕出口 0 是空的，它也得等出口 2 腾出来。

所以，入口里等的是空闲的收集单元，出口里等的是 LD/ST unit。两边都按 scheduler 分槽。

### 2.5 Operand collector 和寄存器堆

![Operand collector 与寄存器堆](./fig/4-LDST-operand-collector.png)

一条 load 通常要读地址寄存器。换成 store，还要读准备写出去的数据。operand collector 把这些源寄存器的读请求排好，哪个先读、哪个要等，由寄存器 bank 的仲裁结果决定。

| 部件 | 每个 SM 的配置 | 怎么用 |
| --- | --- | --- |
| 通用收集单元 | 16 个 | 每个 scheduler 分到 4 个，每个单元放一条指令 |
| 通用收集口 | 16 个输入口、16 个输出口 | SP、SFU、MEM 等通路共用 |
| 寄存器堆 | 65536 个寄存器，16 个 bank | 每个 scheduler 用其中 4 个 bank |
| 寄存器读带宽 | 1024 B/拍 | 整个 SM 共用，WGMMA 的寄存器读也会占用这份带宽 |

每拍 operand collector 走 4 步。每一步都按同样的顺序做下面三件事。

1. **送出已就绪的指令。** 源操作数都读完了，对应的出口槽也空着，就把指令送过去。
2. **读寄存器。** 各 bank 从等待读取的请求里挑选。同一个 bank 在这一步最多接受一次读。写回已经占用的 bank，这一步就不能再读。4 步合起来共用这一拍的读带宽。
3. **接收新指令。** 各输入口依次看 SP、SFU、MEM 等入口。每种入口一次最多接走一条。看到 MEM 时，先挑出本 scheduler 还有空闲收集单元的指令，再从中选最早发射的那条。

按普通 warp 的一个源寄存器算，一次读占 32 × 4 B，也就是 128 B。1024 B 全用来读这类操作数，一拍最多读 8 个。碰到 bank 冲突，或 WGMMA 用掉了一部分带宽，就可能读不满 8 个。

比如入口 0 和入口 1 都有指令，入口 0 的指令发射得更早，但 scheduler 0 的 4 个收集单元全满了。这时只要 scheduler 1 还有空闲单元，入口 1 的指令就能先进去。

源码位置见 `src/gpgpu-sim/shader.h` 的 `step()`（871 行），`src/gpgpu-sim/shader.cc` 的 `create_exec_pipeline()`（593 行）、`read_operands()`（4131 行）、`register_bank()`（8053 行）、`allocate_cu()`（8139 行）和 `allocate_reads()`（8231 行）。两份配置的收集单元和 bank 数量分别见配置文件第 115～124 行、第 183～191 行。

### 2.6 LD/ST unit 服务口

到了这里，4 个出口才合到一起。服务口空着时，LD/ST unit 从这 4 个出口里挑发射最早的一条。还停在入口或收集单元里的指令不参加这次挑选。

两份配置默认都没有额外的 LDSM 排队。服务口一次只放一条 warp 指令。它还有请求没送完，后面的指令就只能在出口等。它让出服务口后，已经送出去的请求还可以继续在 bank 流水线里走，或者在 SM 外等数据。

对一条非 shared 的 load，LD/ST unit 接手时还会按请求笔数给每个目的寄存器记一笔账。比如前面的 R8 要等 4 笔请求，就先记 4。每完成一笔减 1，减到 0 才能释放 R8。

源码位置见 `src/gpgpu-sim/shader.cc` 的 `ldst_unit::can_issue()` 和 `ldst_unit::issue()`（5495～5569 行）。

### 2.7 L1D 和互连通路

H100 上普通 global 访问走 L1D。只有指令明确要求绕过 L1D，或 L1D 被关掉时，请求才直接进入互连。略，详见[2-L1D架构.md](./2-L1D架构.md)。

除了 global / local，还有下面三条通路。

| 通路 | 服务什么 | 数据在哪里 | H100 上实际怎么走 |
| --- | --- | --- | --- |
| Shared memory | 同一 CTA 内线程共享的片上存储 | SM 内部 | 先处理 bank 冲突和字节带宽，只有 load 再走 29 拍流水线 |
| 常量通路 | 常量内存、内核参数 | 先看 SM 内的常量 cache，缺失再出 SM | 配置成完美命中，服务口直接视为完成 |
| 纹理 cache | 纹理空间的只读访问 | SM 内的只读 cache，缺失再出 SM | 遗留路径；现代 `.nc` load 走 L1D |

### 2.8 Shared memory

![Shared memory 通路](./fig/4-LDST-shared.png)

Shared memory 是 SM 内的片上 SRAM，给同一个线程块里的线程交换数据。访问它留在 SM 内。

H100 配置里，L1 和 shared memory 共用一块 256 KiB 的片上存储。Shared memory 上限约 228 KiB；每个 CTA 默认可用 48 KiB，kernel 声明后最多约 227 KiB。剩下的容量划给 L1D。

Shared memory 被分成 **32 个 bank**。每个 bank 一次提供一个 4 B 字。地址按字交错：`bank = (addr / 4) % 32`。相邻的 4 B 字落在相邻 bank 上。

```text
字地址  0  1  2 ... 31  32  33 ...
bank    0  1  2 ... 31   0   1 ...
```

LD/ST unit 这边和 shared memory 相关的硬件是：


另外还有一块 SM 级的字节带宽仲裁器。LD/ST unit、TMA、跨 SM 的 DSM 访问共用它。两份配置没有限制每拍字节数，但申请之后仍要再等一拍。每个 cluster 周期开始时，先给这份带宽做一次分配，再推进 SM。

本地 shared 访问的时序分三段。

**第一段：bank 冲突占用服务口。** 一条 warp 的 32 个 lane 同时访问。落到不同 bank 的访问可以一起完成；落到同一 bank、但不是同一个 4 B 字的访问必须串行。

H100 的 PTX 配置按整个 warp 一起统计：看每个 bank 上出现了多少个不同的字，取最大值，作为这条指令要占用服务口的拍数。

- 32 个 lane 访问 32 个不同 bank：1 拍
- 多个 lane 读同一个字：仍算 1 拍，相当于广播
- 多个 lane 访问同一 bank 的不同字：有几个不同的字，就占几拍

PTX 配置下，按固定宽度处理的 `ldmatrix` 至少占 4 拍。SASS 配置把宽访问拆成物理事务，既看冲突最重的那笔事务要几拍，也看所有事务合起来要几拍，取较大的值。这里把能一起服务的一批 bank 访问叫一个 wavefront。普通 shared load 每拍最多处理 4 个 wavefront，`stmatrix` 每拍处理 1 个。

第 2.3 节说的 4 拍是 SASS 下同一个 scheduler 两次发射 `ldmatrix` 的最小间隔。这里算的是指令到了服务口以后要占几拍。

**第二段：申请字节带宽。** bank 冲突时间走完后，LD/ST unit 按“活跃 lane 数 × 每个 lane 的字节数”登记需求。本拍先登记，下一拍才能取到配额。配额不够就继续等。远程 DSM 访问单独处理，等 cluster 上这个 warp 的远程操作结束，跳过这一步本地带宽申请。

**第三段：load 走固定延迟，store 在服务口结束。** Shared load 离开服务口后，进入 29 拍流水线，再经写回口把结果写入寄存器。Shared store 在服务口做完即可离开，并记下这次写何时对后续 barrier 可见。

源码位置见 `src/gpgpu-sim/shader.cc:4512`、`:5936`、`:5977`、`:7619`、`:8512`，`src/abstract_hardware_model.cc:341`，`src/abstract_hardware_model.h:249`，`src/gpgpu-sim/smem_service.h`，以及 `configs/SM90_H100/gpgpusim.config:142`、`:153`、`:159`。

### 2.9 常量通路

![常量 cache 通路](./fig/4-LDST-constant.png)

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

关掉完美常量 cache 时，服务口每拍最多向常量 cache 提交一笔请求：

- **命中。** 这笔访问当场完成，对应目的寄存器的待完成计数减一。
- **缺失，或数据还在路上。** 请求被 cache 接收后离开访问队列。数据回来并写回寄存器后，这笔 load 才完成。
- **MSHR 满、合并满、出站队列满、或没有可分配的行。** 请求留在当前指令里，下一拍重试。服务口继续被这条指令占着。

常量 cache 的命中不走 L1D 那种 39 拍 bank 流水线。缺失返回后，结果要和 shared load、纹理结果、L1D 缺失返回一起竞争同一个写回口。

回到两份 H100 配置，LD/ST unit 跳过这份 64 KiB cache。当前指令的常量访问队列被一次清空；若是 load，目的寄存器的待完成计数按访问笔数一次减完；计数归零后，指令在服务口直接完成，并释放 scoreboard。64 KiB 常量 cache 仍然存在，这条配置不让它产生缺失延迟。

源码位置见 `src/gpgpu-sim/shader.cc:4807`、`:5437`，`src/gpgpu-sim/gpu-cache.cc:1963`，`configs/SM90_H100/gpgpusim.config:182`，以及 `src/gpgpu-sim/gpu-cache.h:569`。

### 2.10 纹理 cache

![纹理 cache 通路](./fig/4-LDST-texture.png)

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


纹理 cache 接受一笔请求时，命中和缺失都先进入 fragment FIFO，之后再排队进入 result FIFO。接受条件是：fragment FIFO、request FIFO、reorder buffer 都还有空位。任一队列满，请求被拒绝，当前指令停在服务口。

接受之后：

- **命中。** 访问进入 fragment FIFO，标记为命中。后续周期里，只要 result FIFO 有空位，它就可以进入 result FIFO。
- **缺失。** cache 立刻占用目标行，把下层请求放进 request FIFO，并在 reorder buffer 里登记。数据从互连回来后，对应 reorder buffer 项变为就绪。fragment FIFO 的队头若是这笔缺失，要等 reorder buffer 队头就绪，才能进入 result FIFO。结果按缺失发出的顺序返回。

每个 LD/ST 周期，纹理 cache 自己推进一次：request FIFO 里有请求且互连接得下时，送出一笔下层请求；fragment FIFO 队头已经就绪、且 result FIFO 有空位时，把结果送进 result FIFO。

LD/ST unit 的写回仲裁看到 result FIFO 非空时，取出一条结果，去竞争写回口。纹理 load 的目的寄存器要等到这次写回成功，待完成计数才减一。纹理 cache 的数据口和填充口在模型里始终视为空闲。真正限制吞吐的是上述几个 FIFO、reorder buffer，以及写回口每拍只能提交一条结果。

源码位置见 `src/gpgpu-sim/shader.cc:4840`、`:5437`、`:5709`，`src/gpgpu-sim/gpu-cache.cc:2185`、`:2227`、`:2267`，以及 `configs/SM90_H100/gpgpusim.config:179`。

### 2.11 响应 FIFO 和写回口

从互连回到这个 SM 的访存响应先进入响应 FIFO。默认深度为 2。两项都占满时，cluster 就得等它腾出空位，才能再往这里送响应。每拍看队头是哪一类。

- L1D 读返回：填 L1D，并把对应的缺失项标成就绪。
- 绕过 L1D 的读返回：准备写回寄存器。
- store 写确认：减少该 warp 尚未确认的写。
- 纹理 / 常量返回：填对应 cache。

L1D 缺失返回填完后，挂在该项上的各笔原始 load 会变成就绪请求。它们还要再经过写回口，真正写入寄存器后，才算这笔 load 完成。

写回口有一个暂存槽，每拍最多向寄存器堆提交一条结果。五个来源轮流获得机会：shared 流水线出口、纹理结果、常量结果、绕过 L1D 的返回、L1D 缺失返回。本拍选中的结果先放进暂存槽，最早下一拍才写寄存器。寄存器堆的 bank 冲突时，暂存槽里的结果会继续占着，直到写成功。

源码位置见 `src/gpgpu-sim/gpu-sim.cc:647` 和 `src/gpgpu-sim/shader.cc:4973`、`:4977`、`:5621`、`:5689`、`:5784`、`:7851`、`:9592`。

## 3. 工作流程

### 3.1 发射和访问请求

scheduler 发射的是一条 warp 指令。等它进了 LD/ST unit，服务口拿到的是这条指令和它带来的访问队列。队列里有多少笔请求，取决于各个活跃 lane 访问了哪里。

- **普通 global / local 读写。** 活跃 lane 的地址按 32 B 一段合并。同一段里的多个 lane 合成一笔请求。地址分散时，一条 warp 指令会变成多笔 32 B 请求。跨 128 B 边界的访问会拆开。
- **Constant / texture。** 分别按 64 B 行和 128 B 行合并。同一 warp 里落到同一行的 lane 合成一笔请求。
- **Shared。** 访问队列保持为空。模拟器根据 32 个 bank 上的冲突，算出这条指令要占用服务口多少拍。矩阵访存还要看指令给出的宽度和所用配置，见第 2.8 节。

一条 warp 指令如果拆出了多笔请求，这些请求要按顺序送出。送不完，服务口就不能接待下一条指令。`membar` 不生成访问请求。

源码位置见 `src/abstract_hardware_model.cc:293`、`:341`、`:535`、`:543`、`:588`。

### 3.2 一个周期里发生什么

![LD/ST 每拍工作顺序](./fig/4-LDST-workflow.png)

前面按一条指令经过的先后顺序讲。换成看同一拍，SM 先做写回和执行，再收集操作数，然后发射，最后做 4 轮译码和取指。

所以，这一拍刚发射到 MEM 入口的指令，最早下一拍才会被收集单元接走。这一拍刚送到 MEM 出口的指令，也要等下一拍 LD/ST unit 才能取到。

执行阶段里，LD/ST unit 每拍运转一次。它先处理手上的指令，再看能不能从出口接下一条。处理手上的工作时，顺序如下。

1. **写回。** 先把已经暂存的结果写入寄存器堆。暂存槽空着时，从 5 个来源里按轮转选出下一个就绪的结果，放进暂存槽，留给后续周期。
2. **推进 shared 流水线。** 已经离开服务口的 shared load，在 29 拍流水线里向前走一格。
3. **收响应。** 看响应 FIFO 的队头。队头可能是 L1D 读返回、纹理返回、常量返回、绕过 L1D 的读返回，或 store 的写确认。两份配置下每拍最多处理一个队头。队头送不走，后面的响应也得等。
4. **推进 cache。** 纹理 cache、常量 cache、L1D 各自向前走。L1D 若有已经排好的下层请求，就尝试送进互连。
5. **查 L1D。** 4 个 bank 各自用队头那笔已经走完 39 拍的请求去查 L1D，然后能往前走的请求各移一格。
6. **服务当前指令。** 按这条指令的地址空间，把它的请求送进 shared、常量、纹理或 L1D/互连。送不进去就停在服务口，下一拍再试。
7. **指令离开服务口。** 请求都送完后：shared load 进入 29 拍流水线；其他 load 可以离开服务口，但寄存器要等数据真正回来才释放；store 在服务口完成发送即可离开。

按这个顺序看，下面三个时间点就能分清楚了。

- 本拍服务口刚空出来，就可以接下一条指令。新接进来的指令要等下一拍才开始送请求。
- 本拍刚送进 L1D bank 尾部的请求，一路畅通也要再等 39 拍才会被查询。
- 本拍 L1D 新产生的下层请求，要等到下一拍才有机会从 miss 队列送进互连。

源码位置见 `src/gpgpu-sim/shader.cc:6865`、`:4236`、`:5777`、`:5908`、`:5919`。

### 3.3 指令何时完成

看 load，要分清服务口什么时候空出来、结果什么时候能用。看 store，还要看写确认或写入的可见时间。

| 类型 | 服务口何时空出 | 离开服务口后还要看什么 |
| --- | --- | --- |
| shared load | bank 冲突和字节服务结束后，且 29 拍流水线入口空闲 | 写回成功时 |
| shared store | bank 冲突和字节服务结束，不用等 load 流水线 | 服务口结束后更新 store 可见时间 |
| L1D load，全部命中 | 全部请求进入 bank 流水线 | 各 bank 队头命中，且该寄存器的访问计数归零 |
| L1D load，有缺失 | 全部请求进入 bank 流水线 | 命中和缺失返回都处理完，待完成计数归零 |
| 绕过 L1D 的 load | 全部请求注入互连 | 响应写回之后 |
| 常量 load（H100 完美 cache） | 访问队列被一次清空 | 待完成计数当场减完后释放 scoreboard |
| 纹理 load | 全部请求被纹理 cache 接收 | 结果经写回口写入寄存器之后 |
| global/local store | 全部请求进入 bank 流水线或注入互连 | 写确认回来后，尚未确认的写减一 |
| `membar` | 进入服务口后即可离开 | 发射时记下 barrier 状态，等 scoreboard 无待写寄存器、store 全部确认、远程 DSM 操作结束后解除等待 |

所以，一条 global load 让出服务口时，可能连第一次 L1D 查询都还没做。它会不会缺失，要等请求走到 bank 队头才知道。

源码位置见 `src/gpgpu-sim/shader.cc:5935`、`:5961`、`:5975`，以及 `src/gpgpu-sim/shader.cc:2886`、`:7776`。

## 4. 用几条指令把流程串起来

### 4.1 一条 global load，4 笔请求

![示例 · Global load](./fig/4-LDST-example-global.png)

再看前面那条 `load R8, [R2]`。假设 32 个 lane 全部活跃，每个 lane 读 4 B，从一个按 128 B 对齐的地址开始，挨着读完 128 B。合并后得到 4 笔 32 B 请求，正好各去一个 bank。

假设这条指令由 scheduler 2 发射，走普通 scoreboard 路径。把 4 笔请求进入 bank 流水线的这一拍记为第 t 拍。下面的拍数按源码顺序推算，假设流水线畅通。

| 时间 | 这条 load 走到了哪里 | R8 的状态 |
| --- | --- | --- |
| 发射时 | 进入入口 2，算出各 lane 地址，合并出 4 笔请求 | scoreboard 占住 R8 |
| 收集操作数时 | 收集单元读 R2，读完送到出口 2 | 还不能用 |
| 第 t−1 拍 | LD/ST unit 从出口 2 接走这条 load | 记下还有 4 笔访问 |
| 第 t 拍 | 4 笔请求一起进入 4 个 bank，服务口空出来 | 仍有 4 笔 |
| 第 t+39 拍 | 4 个 bank 分别查 L1D | 每命中一笔，计数减 1 |

**如果 4 笔都命中，** 这一拍计数就从 4 减到 0，R8 释放。后面的 add 在这一拍轮到它发射时，就可以用 R8。

**如果 3 笔命中、1 笔缺失，** 计数就停在 1。缺失的那笔从 L2 回来，填进 L1D，再经过写回口，写成功才把最后这个 1 减掉。两种情况下，服务口都在第 t 拍就空出来了。

### 4.2 一条 shared load

![示例 · Shared load](./fig/4-LDST-example-shared.png)

假设 32 个 lane 各读一个 4 B 的字，正好落在 32 个不同的 bank 上。按 PTX 配置，第一拍就走完 bank 冲突计数，并在这一拍登记 128 B 的带宽需求。下一拍拿到全部配额，流水线入口也空着，就能进去。

把进入 shared 流水线的这一拍记为第 t 拍。一路畅通，第 t+29 拍结果被选进写回暂存槽，第 t+30 拍才写入寄存器。所以 29 拍只算 shared 流水线这一段。前面等 bank、申请带宽，后面等写回，都要另外算。

### 4.3 一条常量 load 和一条纹理 load

![示例 · 常量与纹理 load](./fig/4-LDST-example-readonly.png)

这两条指令读的都是只读数据，完成的位置却不同。常量 load 在两份配置下都按完美命中处理，服务口清空访问队列，减完计数就能释放目的寄存器。纹理 load 即使命中，也要从 fragment FIFO 走到 result FIFO，再等写回口。

## 5. 各部件卡住时会发生什么

| 卡住的位置 | 直接后果 |
| --- | --- |
| warp 的指令缓冲空了 | scheduler 这一拍没法从这个 warp 发射 |
| scoreboard 冲突，或显式依赖还没满足 | 这个 warp 的下一条指令发不出去 |
| 本 scheduler 的 MEM 入口满，或用到的 MIO 队列没有空位 | 这条指令还得留在指令缓冲里 |
| 本 scheduler 的收集单元全满 | 入口里的指令没人接，其他 scheduler 仍可用各自的收集单元 |
| 寄存器 bank 冲突，或读带宽用完 | 没读完的源操作数留到后面的步骤或下一拍再读 |
| 本 scheduler 的 MEM 出口满 | 操作数已经读齐，指令仍占着收集单元 |
| LD/ST unit 服务口忙 | 4 个出口里的指令都得等 |
| L1D 某个 bank 的尾部满 | 当前这笔和后面的请求都送不出去，指令继续占着服务口 |
| L1D 某个 bank 的队头重试 | 这笔请求留在队头，后面的请求逐渐把这条流水线塞满 |
| 响应 FIFO 的队头送不走 | 后面的响应跟着等，FIFO 满了以后 cluster 也送不进来 |
| 写回暂存槽里的结果写不进寄存器堆 | 旧结果留在槽里，其他等这个口的结果也进不来 |

比如看到 scheduler 2 发不出新的 load，可以先看入口 2。入口 2 满了，就看它的收集单元。收集单元都在等出口 2，就再看服务口正在送哪条指令、还剩几笔请求。这样一路往后看，就能分清是这条 load 自己还没就绪，还是前面的指令一直没走。
