# 项目持久记忆

## 当前结论（2026-12-26，用户确认）

本节是最新结论。下文或其他文档与本节冲突时，以本节为准，并顺手改正过时的那一处。细节见各条链接的文档。

### DSL 与 Triton 的关系：接受的程序必须是 Triton 程序的 refinement

对照对象是 Triton 3.7.1 的默认行为，不凭记忆判断，用 Triton 源码或真机结果核对。

| Triton 3.7.1 | DSL |
|---|---|
| 拒绝 | 必须拒绝 |
| 能编译，真实 kernel 会用 | 必须接受，结果一致 |
| 能编译，corner case（真实 kernel 基本不这么写） | 可以拒绝，要明确报错，并把理由写进不支持清单 |

- 接受的程序，结果必须与 Triton 一致。算不出时可以没有值，不能给出不同的值。结果难以对齐的少见写法，直接拒绝即可，不为它扩展语义。
- 是不是 corner case，靠搜索真实 kernel 源码（例如 VeriTileBench 收录的）判断。以后有 kernel 用到，就补上支持。
- 是否合法取决于常量取值时，写 kernel 时无法报错，由定理的标准启动条件排除。
- 所有不一致和不支持之处，连同理由，记在 [TritonSubset.md](documents/TritonSubset.md) 的 “Unsupported or Not Yet Faithfully Modeled”。不在代码里悄悄放过。
- `tl.reduce`、`tl.map_elementwise`、`tl.dot_scaled` 用户决定先不做。
- 同一根因引出多个问题时，直接改根本做法，不逐个补特例。
- 差分测试在 [experiments/triton_differential](experiments/triton_differential/README.md)。

### 大括号里只写 Triton 语法

- `triton { … }` 里是能贴回 Python 的 Triton 源码，按 Python 的缩进和换行读。`$(…)`、`:=`、大括号语句块、`tl.for`、`tl.if`、`«»`、`--` 注释都报错；常量直接写名字。不再新增 DSL 自造写法。
- `lowered_triton { … }` 是内部形式，只给 DSL 自己的改写步骤用，以及给针对降级结果的测试和证明用。例子、题目和文档一律写 `triton { … }`。旧文件用 `scripts/convert_source_text.py` 转换。
- 指针的元素类型写在大括号外：`triton (X : *i64, O : *fp32) { … }`，或写在调用签名里。大括号里的 `tl.region` 报错；读写没有声明类型的指针也报错，不当作实数。
- 运行时整数参数必须写明类型（`tl.int32`、`tl.int64` 等）。导入的 kernel 没写时由我们补标注。
- 具名整数常量不写类型时按 int32 处理。int32 装不下但在 64 位以内的，要写明类型，如 `tl.full([], K, tl.int64)`。超出 64 位的，Triton 不编译，字面量直接报错，具名常量不属于标准启动。
- int32 值一律带符号，包括指针和块指针的偏移。

### 正确性：`io ⊨[M] f`

- 正确性是实数意义上的，整数按 Triton 的整数语义计算。不证明某个舍入模型下的正确性。
- 头条写成 `io ⊨[M] f`，`M : TritonConfig`（`default` 或 `debug`）写在陈述里，放在例子的 `TritonCorrect.lean`。含义是：每个标准启动都能跑完、计算 `f`、每次实际执行的读写都在缓冲区内，并且不改动其他内存。
- 对外的正确性定理只有 `io ⊨[M] f`。`Spec.Real (io ⊨ f)` 是无界整数版本，不含内存安全，只作证明的中间引理：不标 `specification`，放在 `Proofs/RealCorrect.lean`。头条由它加上 `io.RunsSafely`（不溢出、不越界，在 `Proofs/NoOverflow.lean`）合并得到（`Implements.toTriton`）。不再给各种 `⊨` 形式补内存安全。
- VeriTileBench 的题目还没有升级到 `⊨[M]`，在升级前保留顶层的 `RealCorrect.lean` 作公开入口。
- 标准启动的条件由 kernel 和窗口自动算出：形状合法、具名常量在类型范围内、每个窗口末尾不超过 2^31。这些前提不逐条写进定理。
- 数学条件（如 `0 < ε`、`tau ≠ 0`）仍写在陈述上。要在标准启动以外的条件下陈述时，用 `io ⊨[M, P] f`，由 `P pid` 代替标准启动条件。

### 等价性：`original ≡[M, R] candidate`

- `M` 与 `⊨[M]` 是同一个 Triton 配置，`R` 只是规则表。两者不混用。
- 标准启动条件只加在原程序上。候选能编译、不溢出、访问安全都是结论，并对每个 pid 成立。
- `lhs ≡[R] rhs` 只表示标量项或程序语法之间按规则的推导，不执行 kernel，也不涉及整数。两个 kernel 的等价一律写 `≡[M, R]`；下文 2026-11-27 一节里说 kernel 的公开 `≡[R]` 定理时，也按 `≡[M, R]` 理解。
- 浮点运算是 opaque 的，不使用 IEEE-754 逐位语义。哪些规则成立，由 GPU 上的数值测试判定，再通过规则表证明等价。
- 每条规则是带完整类型的严格等式：操作数 dtype、计算精度、intrinsic 和输出 cast 都是规则的一部分，只在类型完全匹配处使用。守卫只要求操作数和结果有限，不按采样范围收紧。
- 证明用到哪些规则，用 `#print_fp_assumptions` 查看；整张规则表用 `#print_spec` 查看。
- 写法与判断见 [CorrectnessSurfaces.md](documents/CorrectnessSurfaces.md)。

### 协作约定

- 每个 PR 合并前都要得到用户当次同意，以前的同意不沿用到下一个 PR。推送新分支、开 PR、发或关 issue 同样先问。不强推，不开自动合并。
- 未讨论定的问题先和用户谈，不直接发到 issue。
- 实现上的小取舍自己定，只报结果；方向性决定才问用户。
- 报告“通过”前看退出码和实际检查的模块数。没验证的部分直接说明。
- 引用代码事实前先核对 `origin/main`，本地 `main` 可能落后。

## 题目目录结构

新建或整理题目时，题目目录的顶层统一为以下七项：

```text
<task>/
├── <task>.py
├── Kernels.lean
├── TritonCorrect.lean
├── FPEquiv.lean
├── IO.lean
├── Contract.lean
└── Proofs/
```

- `<task>.py` 集中保存修复后的 Triton 原程序及已有的比较候选，用不同的函数名区分，并共用适用的 host 输入检查和调用逻辑。
- `Kernels.lean` 保存可直接对照 Python 的实际 Triton 函数体。`IO.lean` 管理输入输出绑定、内存布局和调度，原程序与候选共用适用的接口。`Contract.lean` 写清输入前提和调用约束。
- `TritonCorrect.lean` 是正确性的公开入口（`io ⊨[M] f`），`FPEquiv.lean` 是原程序与候选等价性的公开入口。还没有升级到 `⊨[M]` 的题目用 `RealCorrect.lean`（更旧的用 `Correct.lean`）作入口，工具仍能识别；每题只能有一个正确性入口。升级时同步导入、清单和验证记录。
- 题目专用的目标结果组装、执行引理、安全性及证明连接放进 `Proofs/`，按职责需要分子目录。题目说明可放在 `Proofs/README.md`，验收证据放在 `validation/`。跨题共用的定义放在实际共享入口或公共库。
- 源码对照工具从 Python 和 Lean 源码发现函数配对。新整理的目录使用自动发现，已有 `jit-correspondence.json` 按原快照的验证状态迁移。

## Kernel 源码与文件职责

- `Kernels.lean` 是实际原程序和已有候选的共享源码入口。优先直接写可逐行阅读的标准 `triton { ... }`；运行标量使用明确的参数声明与调用绑定，保留源码精度、转换、分支、mask 和运算顺序。
- 可复用的原始函数体直接定义在题目的命名空间下，使用 `def <name>Source : SourceProcedure := with_triton_params (...) constexpr_args [...] in triton { ... }`。形参按 Python 函数头的顺序声明，`constexpr_args` 对应 `tl.constexpr`，需要符号化验证浮点 constexpr 时才填写块外的 `fp32_constants`。花括号内逐行保留 Python 函数体，包括注释、转换、索引、mask 和调用顺序。
- 绑定后生成的 kernel 入口使用 `<name>Kernel`（或保留 Python 拼写的 `<name>_kernel`），显式写出 `ComputeKernel`。单独实例化使用 `instantiate_source_procedure`。从另一段 Triton 调用时，用块外的 `source_procedures` 将 Python 函数名绑定到同一份源码，并保留调用方的实际参数和顺序。只直接生成 kernel 的函数体可使用 `with_triton_call … in triton { ... }`。有返回值或特殊参数更新的 helper 保留原有语义类型，同样使用 `with_triton_params … in triton { ... }`。固定 ABI 及重绑定过程分别添加块外的 `signature profile` 和 `rebinding_signature profile`，外部函数用块外 `with_triton_imports [...]` 绑定。并发控制源码使用其控制语义入口。
- 源码和 kernel 的名称应说明实际职责，原版和候选按同一约定命名。源码定义不再添加 `Bodies` 分组。主定理接到实际源码的实例；用于证明的程序分解和较一般的参数视图应有明确的等式或语义连接。
- 不用任务自定义的整段源码生成宏、手写语句 AST、先赋占位值再删除语句、或 `take/drop/map` 等语句列表手术构造权威 kernel。已有这类写法列为源码可读性整理项；整理应证明新旧完整程序相等，或提供明确的语义连接，不能悄悄改变程序。
- 必要的程序分解、AST 等式与重写证明仍可留在 `Proofs/`；不能把实际源码藏在 `Proofs/`，再让 `Kernels.lean` 反向导入它。多个题真正共享同一源码时可以明确引用共享的源码入口，不要求复制程序；真实多阶段程序的调度组合也不因存在组合而自动成为问题。
- `IO.lean` 可独立存放逻辑张量与内存位置的对应、运行参数绑定及调用调度；`Contract.lean` 规定允许的输入及独立数学规格。IO 描述不能代替正确性证明，输入检查也不能代替 Tensor 与内存的连接证明。主定理必需的条件必须在主定理或其公开判断中明确出现。
- 同一个具体 IO 接口只维护一份完整描述，放在题级 `IO.lean` 或明确的共享 IO 模块。`TritonCorrect.lean`、`FPEquiv.lean` 可留选择解释或程序的薄实例，不复制完整 read/write/mask/schedule；可复用的纯 IO 数据与 `Proofs/` 中的执行、安全及连接证明分开。真实不同的编码、通道、观察或调度可保留不同视图，说明差异；去重时保留完整定义的相等或语义连接证据，不扩大验收范围。
- 同题的内存接口和供数学主入口使用的逻辑视图集中在 `IO.lean`，可用 `IO`、`Logical` 等内部命名空间分层；不再仅因属于逻辑视图就另拆 `LogicalIO.lean`、`LogicalCoordinates.lean` 等文件。完整判断等价与执行连接证明仍放在 `Proofs/`；共享库中的通用 Logical IO 类型不受此题级文件约定影响。合并须保留原声明名称、定义体和完整判断，不能引入循环导入；真实不同阶段或编码仍可保留有明确理由的独立接口模块。
- `Reference.lean` 等辅助模块也按实际职责检查：通道拼装与坐标适配归 `IO.lean`，主证明必需的有序公式与连接助手归 `Proofs/`，可选 native 结果及其专属适配归 `Proofs/Misc/`。根据声明的实际使用区分必要与可选，不能仅因名字含 `native` 就移出主 FP 证明链。已有单一职责的独立数学模块可明确复用；兼容导入文件须保持为薄转发，不重新混装定义或增加验收任务。
- 源码组织检查与整题证明完成分别记录。可读性问题不自动撤回已有严格证明；已有完整机器索引投影或精度绑定不能仅因采用抽象表示就记作新正确性缺陷。结构未整理完也不能宣称所有题已符合可读性标准。

## Python 与 Lean 的函数命名对应

新建或整理带 Python 来源的题目时，源码定义与 Python 函数名使用以下固定对应：

- Python 函数名逐字保留，包括前导下划线、snake_case 和已有的 `_kernel` 后缀。以源码描述类型或 JIT helper 类型保存完整函数体的 Lean 定义统一命名为 `<python_name>Source`，即在完整原名后仅追加固定的 `Source` 后缀。有返回值的 helper 同样使用这个命名规则；其类型按语义保留为 `StatementJitFunction` 等，不强制改成 `SourceProcedure`。
- `ComputeKernel` 入口（包括直接包含 `triton { ... }` 的入口）：Python 原名已以 `_kernel` 或 `Kernel` 结尾时直接使用该原名；否则使用 `<python_name>Kernel`。例如 `triton_f4_to_scaled_bf16_kernelSource` 生成 `triton_f4_to_scaled_bf16_kernel`，`rms_matmul_rbeSource` 生成 `rms_matmul_rbeKernel`。
- 同一函数已有多个 dtype、标量/指针或 constexpr ABI 视图时，使用明确的外层命名空间区分（如 `FP16`、`BF16`、`ScalarOffsets`、`Policy8`）；叶子名称仍保留完整 Python 函数名及上述固定后缀。保持各视图既有的类型、常量绑定及证明范围。
- `jit_functions`、`source_procedures` 等调用绑定，左边保留 Python 中实际调用的名字，右边绑定相应的 `<python_name>Source`，如 `jit_functions [_fp4_packed_to_bf16 := _fp4_packed_to_bf16Source]`。被调用函数的源码来自其他 Python 模块、使用 import alias 时，左边保留调用方的实际别名，右边指向被导入函数原名对应的 Source，并由源码对照工具检查导入关系。
- 原程序、已有候选和 helper 均遵守相同规则，每个 Python 函数只维护一份权威函数体；实例化与证明复用该定义。纯 Lean 规格、证明助手和 ABI 元数据不受 Python 函数名后缀规则约束。
- 改名须同步实际调用绑定、证明引用、测试、文档及自动生成的源码对照/验收记录。保留 Python 与 `triton { ... }` 内的函数体、公开定理条件及数值假设，并重新验证当前源码与受影响证明。不能仅因改名或编译通过就更新为完成。

## Real 与 FP 的证明路线

### 主入口的公式、前提与范围（2026-10-22）

- `TritonCorrect.lean` 的主入口按 examples 使用 `题级IO ⊨[M] fun 逻辑输入 输出索引 => 数学公式`（未升级的题目用 `RealCorrect.lean` 的 `Spec.Real (题级IO ⊨ …)`）；有输入域、调度或多通道时保留对应的公开判断及其条件，不能为了统一符号删掉前提。`⊨[M]` 只是相应 `ImplementsOn` 判断的记号（`⊨` 是 `Implements`），不改变其执行、安全、输出与 frame 含义。
- 单一矩阵输入、逐行输出等常规逻辑接口应直接展示 `xs row col`，不在主公式中暴露通道编号、扁平地址及其界限证明。逻辑坐标与既有 IO 的双射、调用调度放在 `IO.lean`，完整判断的等价连接放在 `Proofs/`；调度可由逻辑 IO 携带，但覆盖条件仍须公开。不能只换一个 `⊨` 符号，或为缩短入口丢掉输入、输出、执行、安全及 frame 条件。
- 通用张量公式的逻辑接口应具有真实的数学输入、输出类型；仅给原 `ChannelValues`／扁平数组增加访问器或换名，不能代替具名张量与逻辑坐标。多输出、混合类型和多阶段可保留其真实结构，但通道拼装与 `Fin.cases` 编码归入 IO；相邻数学定义不能借此隐藏原始存储接口。
- 逻辑视图必须保留全部原数据。存在任意 stride、别名或未使用后缀，无法直接与稠密张量双射时，可使用“具名数学数组 + 完整 backing + 两者连接等式”的图结构，并证明完整双射与旧新判断等价；不能把相互约束的视图说成任意独立输入。原接口已是 `Fin B → ℝ` 这类逻辑数组时，有限有效子行的嵌入可仅移到 IO 访问器，不强制新增记录或改变 `B` 域。
- 主入口须让读者看到实际数学结果；不能只写不透明的 `reference`／`formula` 名称或用一层 `fun xs => reference xs` 冒充展示。简单公式直接展开；复杂多输出或真实多阶段目标可在同一读者文件旁明确展示独立纯数学定义，主入口保留清楚的逻辑索引与通道。复用既有定义，并证明相等或语义连接，避免另维护一套规格。
- 主入口的数学范围必须与 `Contract.lean` 的独立规格一致。区分逻辑尺寸与 tile/block 尺寸；例如完整 `n` 列 softmax 的求和范围应是 `n`，从带 mask 的 `B` 列窗口结果连接过去须明确 `n ≤ B`。窗口、单程序、完整 grid、真实多阶段结果不能互相冒充；需要的覆盖、分离、配置、边界与分支条件必须公开。
- Python assertion、输入契约和定理条件要有明确对应；由现有 launch/configuration 推出的覆盖条件直接证明，不无端增加 Python 输入限制。通用内存绑定与访问界限可以由公开 IO 判断提供，不能用“IO 已定义”代替程序证明，也不把可选 Tensor/host 应用重新列为逐题必做。
- `FPEquiv.lean` 检查实际原程序与候选、源精度与转换、计算顺序及规则域的连接；主结论保持 `original ≡[M, R] candidate`（`M` 是 Triton 配置，与正确性的 `⊨[M]` 相同；`R` 只是规则表）。不能用 native 公式、程序自比较、未经说明的窗口或漏分支结果代替完整的既定比较范围。
- 扫描须逐题记录主目标、公开前提、完整范围、证明连接和数值依赖；分别标注展示修正与实质缺口。修改入口后针对性构建，批次集成后检查必要的联合导入和记录一致性。语法扫描、编译通过和既有清单上的完成状态都不能单独当作本轮语义检查通过的证据。
- `python scripts/bench/final_inventory.py --check` 检查当前选定入口和源码导入。用 `--write PATH` 生成快照，再用 `--check --snapshot PATH` 检查构建和审计期间的源码变化。证明验收见逐题独立重放回执。

用户于 2026-10-21 确认并进一步细化：

> Real 类型的运算通过 Mathlib 完成证明。FP 数值规则区分具体模型下的严格证明与按数值标准实验准入的假设；kernel 复用这些规则，不重复展开底层数值证明。

- `Proofs/RealCorrect.lean` 的引理通过 Mathlib 证明目标公式，整数无界；`TritonCorrect.lean` 由它们和 `io.RunsSafely` 得到公开定理。
- `FPEquiv.lean` 的主入口按 examples 写成两个实际 kernel 程序的 `original ≡[M, R] candidate`，明确显示比较的变换。单个源码实现有序 FP/native 公式的 `Implements`／`Observes` 结果是辅助结果，不能替代主等价结论。优先复用已有候选；尚无比较目标时如实记录，不能以自比较或另造无关候选凑格式。
- 主证明必需的公式、索引及连接助手留在 `Proofs/`。可选的单源 FP/native 正确性、host 证明、Tensor 应用、候选正确性应用和审计入口放在 `Proofs/Misc/`，例如 `Proofs/Misc/NativeCorrect.lean`、`Proofs/Misc/TensorBridge.lean`。可选入口可应用主定理；`TritonCorrect.lean`、`FPEquiv.lean` 及其必要的证明助手不依赖可选入口。目录整理不新增逐题 FP32 正确性或 host 证明的验收要求。
- `FPEquiv` 保留有类型的 FP 运算原语及源码精度，按舍入实数语义陈述：每个原语是精确结果加一次只受公理约束的舍入。使用实验准入规则时，结论明确依赖规则集 `R` 及其适用条件。
- 等价证明里没有任何运算（包括加减乘）取具体浮点定义。具体软件模型只用于位级事实与具体输入上的不等见证。
- 没有免证据的规则：每一条算术改写，包括加法和乘法交换，都是规则表中经 two-gates 判决的条目。只在 IEEE 舍入下成立的事实不得进入规则集。
- 规则都经 two-gates 判决作为对舍入的假设进入。软件 IEEE 模型中的证明不替代判决行，也不从实验规则集中移除条目。
- 结果分三类：specification（对每个满足规则表的舍入都成立）、refutation（存在满足规则表的舍入与输入使输出不同，默认取不舍入的实数）、unknown（两者都未证）。
- 不把具体 IEEE 算术语义、逐位舍入实现或 `toReal` 展开作为逐题 FP 等价证明的前置任务，也不因上述分层新增逐题硬件一致性证明或重跑已有适用实验。
- Opaque 的是 FP 数值运算，不是整个 kernel。源码精度、转换、FMA 与分开乘加的区别、计算顺序及程序结构仍须保留；局部规则到 kernel 的连接仍须证明。依赖 `R` 的等价不宣称无条件 IEEE 位值相等。

### `≡[R]` 的量词形状与后端 carrier（2026-11-27）

- 数值判断对 carrier、模型和规则域都全称量化：`∀ (α) (M : Algebra α) (D : Domain α), Models R M D → 操作数合同 M D … → 结论`。不把 carrier 固定成题目专用类型，不把域固定为完整 FP32，不在判断里合取模型存在性。
- `Models` 只在 `WordState`（浮点值都是 FP32 字的编码）上要求规则成立，操作数域里也只有这样的值。应用规则的引理在 `wordBase M` 上绑定操作数后执行片段，操作数的合法性由 guard 经 `Models.word` 提供；不把规则直接应用到任意程序状态。
- 非空真见证使用 `Software.mixedFP32` 或其上的叠加层，BF16 值以 `CastExact.widenBits` 存入同一个 FP32 字。carrier 更大的后端（如 `Value .bf16 × Value .fp32`）要作见证，须先证明它在 `WordState` 上与某个 `strictFP32 rest` 执行一致；库尚无这条通用迁移定理。
- 每个公开 `≡[R]` 定理配一条非空真见证：满足 `Models R M D` 的真实舍入后端，加上满足操作数合同的合法输入。见证后端须满足 `Guarded.FaithfulWords M`（`fp32Bits` 在 FP32 字上单射）：`fp32Bits` 决定哪些值算 FP32 字，把它写成常数会让 `Word` 只剩一个值，`Models` 几乎不再约束该后端。算术规则表的 `Models` 部分直接使用 `Software.UnitOperands.strict_models`。没有见证的定理不记为完成。
- 验收时做替换测试：把候选换成必定执行失败的 kernel 后目标仍可证，即为空真。
- 状态分两句记录：“规则 R 下可改写”与“完整 IEEE FP32 上逐位相等”。已有逐位反例不影响前者。

## FP 规则的证据分类与数值放宽

- **严格证明的规则**：在明确的模型、精度、配置和输入条件下有形式化证明，例如选定具体乘法模型下的交换律。保留和复用这些证明，不要求再通过数值实验证明同一性质。模型内的定理不自动成为所有硬件实现的保证。
- **实验准入的放宽规则**：精确等式一般不成立的改写（如浮点乘法结合律、分开乘加改为 FMA），可以在项目规定的数值验收标准下，经实验接受为 numerical assumption。记录精度、适用条件、采样分布、实验配置、验收指标及证据；缺少验证时明确登记延期，不能声称实验已通过。
- 实验放宽的是改写的数值可接受标准，不会把不成立的精确等式变成严格定理。有限样本通过不证明全域逐位相等，也不自动给出任意 kernel 的整体误差界。`≡[R]` 必须按项目定义理解为依赖规则集的条件性结论。
- 严格证明与实验准入分别标注，不互相冒充；可严格证明的近似误差关系同样属于形式化证明，不必一概归入实验假设。
- 可用规则库、当前主证明实际使用的规则实例、尚缺证据的实验分别计数；按完整精度、后端和适用域连接实际证明依赖，不能把导入或整个规则参数表算作使用。已经准入的规则不计为实验延期；辅助 native 结论的实验单列，不混入主证明完成状态。
- 不因主结论使用具体模型、具体转换／比较或明确的实现绑定前提就记为缺陷或强制接口重构。扫描应指出实际未证明／未准入的数值改写、证据不匹配或独立数学规格问题；这些类别分别统计。
