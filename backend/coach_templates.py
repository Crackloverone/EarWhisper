"""内置一键开练模板库（v2.0 留存钩子）。

目标：消灭「还要自己准备稿本 / 整理题目」的首用阻力，让用户点一下就能 30 秒开练。
- 计算机考研复试高频 20 问：每题含题干、参考要点 4~6 个、一句话标准骨架。
- 期末思政必背大题包：12 道期末闭卷高频题，规范表述与得分骨架。
- 英语口语与考研复试自我介绍：8 道英文高频口语问答（按英文关键词命中判分）+ 英文自我介绍稿。
- 课堂 5 分钟汇报万能结构模板：带分页标记的口语化讲稿，直接用于「5 分钟汇报急救室」。
"""
from __future__ import annotations

import re
from typing import Any


def _q(q: str, answer: str, points: list[str], skeleton: str) -> dict[str, Any]:
    sk = (skeleton or "").replace("；", " → ").replace(";", " → ").replace("、", " → ")
    sk = re.sub(r"\s*→\s*", " → ", sk)
    sk = re.sub(r"(?:→\s*){2,}", "→ ", sk)
    return {
        "question": q,
        "ref_answer": answer,
        "points": points,
        "skeleton": sk,
    }


CS_QUESTIONS: list[dict[str, Any]] = [
    _q(
        "简述操作系统中死锁产生的四个必要条件。",
        "死锁产生必须同时满足四个条件：一是互斥条件，资源同一时间只能被一个进程独占使用；"
        "二是占有并等待，进程已持有部分资源的同时还在申请新资源且不释放已有资源；"
        "三是不可剥夺条件，进程占有的资源在使用完之前不能被外力强行抢占；"
        "四是循环等待条件，多个进程之间形成首尾相接的资源请求等待环。",
        ["互斥条件（资源独占）", "占有并等待", "不可剥夺（不可抢占）", "循环等待（请求环路）"],
        "互斥 → 占有并等待 → 不可剥夺 → 循环等待",
    ),
    _q(
        "进程和线程有什么区别？",
        "进程是资源分配的基本单位，拥有独立的地址空间和文件句柄等资源；线程是 CPU 调度的基本单位。"
        "同一进程内的线程共享地址空间和大部分资源，因此线程创建与上下文切换开销远小于进程。"
        "进程间通信需要借助 IPC 机制，而线程间可直接读写共享变量但必须加锁同步。"
        "一个进程崩溃通常不影响其他进程，而线程崩溃可能导致整个进程退出。",
        ["进程是资源分配单位、线程是调度单位", "地址空间：进程独立、线程共享", "创建与切换开销不同", "通信方式：IPC 与共享变量加锁", "崩溃隔离性不同"],
        "进程管资源、线程管调度；进程独立地址空间、线程共享；切换开销不同；IPC vs 加锁；隔离性不同",
    ),
    _q(
        "简述 TCP 三次握手的过程，为什么不能用两次握手？",
        "第一次握手客户端发送 SYN 报文并携带初始序列号 seq=x；第二次握手服务端回复 SYN+ACK，"
        "确认号为 ack=x+1 并携带自己的初始序列号 seq=y；第三次握手客户端发送 ACK，确认号 ack=y+1，连接建立。"
        "不能两次握手是因为网络中可能存在迟到的失效连接请求：若客户端旧 SYN 迟到而服务端仅凭两次握手就建立连接，"
        "会造成资源浪费与错误连接；三次握手确保双方都能确认彼此的发送和接收能力正常。",
        ["第一次握手 SYN 与客户端序列号", "第二次握手 SYN+ACK 与服务端序列号", "第三次握手 ACK 确认建立", "防止迟到的历史 SYN 建立错误连接", "确认双方收发能力正常"],
        "SYN(x) → SYN+ACK(x+1, y) → ACK(y+1)；两次握手防不住失效的旧 SYN",
    ),
    _q(
        "TCP 为什么需要四次挥手？TIME_WAIT 状态有什么作用？",
        "因为 TCP 是全双工通信，连接的两个方向必须各自独立关闭。主动方发送 FIN 请求关闭，对方先回 ACK 表示收到，"
        "但此时对方可能还有数据未发完，处于半关闭状态；等对方数据发完后再发送自己的 FIN，最后主动方回复 ACK，共四次。"
        "主动关闭方最后进入 TIME_WAIT 状态保持 2MSL，作用一是确保最后一个 ACK 若丢失，对方重传 FIN 时还能再次回应，"
        "二是让本次连接中残留的旧报文在网络中自然消亡，避免污染后续相同四元组的新连接。",
        ["全双工两个方向独立关闭所以四次", "半关闭状态：先 ACK 后等数据发完再发 FIN", "TIME_WAIT 持续 2MSL", "保证最后一个 ACK 可靠到达（重传兜底）", "让旧报文消亡避免干扰新连接"],
        "FIN→ACK→(发完数据)→FIN→ACK；TIME_WAIT 等 2MSL 兜底 ACK 重传并清掉旧报文",
    ),
    _q(
        "简述 TCP 拥塞控制的四个核心算法。",
        "拥塞控制维护拥塞窗口 cwnd 和慢开始门限 ssthresh，核心包括四个算法："
        "慢启动：连接初期 cwnd 从较小值按指数增长，快速探测网络容量；"
        "拥塞避免：cwnd 超过 ssthresh 后改为每个往返时延加 1 的线性缓慢增长；"
        "快重传：接收方收到乱序报文立即重复发 ACK，发送方收到 3 个重复 ACK 不等超时立即重传丢失报文；"
        "快恢复：快重传触发后不把 cwnd 降到 1，而是将 ssthresh 减半、 cwnd 设为减半后的门限直接进入拥塞避免。",
        ["慢启动（指数增长 cwnd）", "拥塞避免（超过 ssthresh 线性增长）", "快重传（3 个重复 ACK 立即重传）", "快恢复（门限减半而非直接降到 1）"],
        "慢启动指数涨 → 过门限线性涨 → 三个重复 ACK 快重传 → 门限减半快恢复",
    ),
    _q(
        "HTTP 和 HTTPS 有什么区别？HTTPS 如何保证安全？",
        "HTTP 是超文本传输协议，默认使用 80 端口，数据以明文传输；HTTPS 在 HTTP 与 TCP 之间加入 SSL/TLS 安全层，"
        "默认使用 443 端口，实现加密传输。HTTPS 通过 CA 数字证书验证服务端真实身份防止假冒；"
        "密钥交换阶段使用非对称加密安全地协商出会话密钥，后续大量数据传输使用高效的对称加密；"
        "同时利用消息认证码（MAC/HMAC）防止数据在传输中被篡改，抵御窃听与中间人攻击。",
        ["HTTP 明文 80 端口、HTTPS 走 SSL/TLS 443 端口", "CA 数字证书认证服务端身份", "非对称加密协商会话密钥", "对称加密传输数据", "完整性校验防篡改与防中间人"],
        "80 明文 vs 443 加密；CA 证书验身份；非对称换密钥、对称传数据、MAC 防篡改",
    ),
    _q(
        "数据库为什么常用 B+ 树而不是 B 树或哈希索引？",
        "B+ 树的非叶子节点只存索引键不存数据记录，因此单个磁盘页能容纳更多键，树高更低（通常 3~4 层），磁盘 I/O 次数更少。"
        "B+ 树所有叶子节点通过指针有序相连，范围查询和排序只需定位起点后顺着链表顺序扫描，效率远高于 B 树的中序遍历随机读。"
        "与哈希索引相比，哈希虽然等值查询是 O(1)，但不支持范围查询、排序和模糊前缀匹配，也无法处理最左前缀原则下的联合索引。",
        ["非叶子节点只存键、扇出高树高低 I/O", "叶子节点有序链表便于范围查询与排序", "哈希只擅长等值查询不支持范围排序", "B 树范围查询不如 B+ 树高效"],
        "非叶只存键所以扇出高、树低 I/O 少；叶子链表扫范围；哈希不支持范围排序",
    ),
    _q(
        "简述数据库事务的 ACID 四大特性及其实现机制。",
        "原子性（Atomicity）：事务要么全做要么全不做，靠 undo log 回滚未提交修改保证；"
        "一致性（Consistency）：事务执行前后数据库都满足完整性约束与业务规则，是其他特性的最终目标；"
        "隔离性（Isolation）：并发事务之间相互隔离互不干扰，通过 MVCC 和锁机制实现；"
        "持久性（Durability）：一旦事务提交，修改永久保存即使宕机也不丢失，依靠 redo log 重做日志与刷盘机制保证。",
        ["原子性：全做或全不做、undo log 回滚", "一致性：满足约束与业务规则", "隔离性：并发互不干扰、MVCC 与锁", "持久性：提交后不丢、redo log 保证"],
        "A 靠 undo 回滚、I 靠锁与 MVCC、D 靠 redo 刷盘，共同保证 C 一致性",
    ),
    _q(
        "数据库事务的四种隔离级别是什么？分别解决哪些并发问题？",
        "并发未加控制会出现脏读、不可重复读和幻读。四种隔离级别由低到高为："
        "读未提交（Read Uncommitted）：最低级别，可能脏读、不可重复读和幻读；"
        "读已提交（Read Committed）：只能读到已提交的数据，解决脏读，但同一事务内两次读结果可能不同，存在不可重复读；"
        "可重复读（Repeatable Read）：同一事务内多次读取同一数据结果一致，解决不可重复读，在 InnoDB 中通过 MVCC 和间隙锁很大程度上解决了幻读；"
        "串行化（Serializable）：最高隔离级别，通过加锁强制事务串行执行，完全避免所有并发问题但性能开销最大。",
        ["脏读、不可重复读、幻读三种并发异常", "读未提交（都不防）与读已提交（防脏读）", "可重复读（防不可重复读）", "串行化（最高隔离、性能开销大）", "MySQL 默认隔离级别是可重复读"],
        "读未提交→读已提交(防脏读)→可重复读(防不可重复读)→串行化(全防)；脏读、不可重复读、幻读",
    ),
    _q(
        "什么是 MVCC？它是如何工作的？",
        "MVCC 即多版本并发控制，核心思想是为每行数据保存多个历史版本，让读写操作不加锁也能并发执行。"
        "InnoDB 通过每行隐藏的事务 ID、回滚指针，配合 undo log 版本链保存历史数据版本。"
        "事务执行快照读时会生成 ReadView（包含当前活跃事务列表、最小活跃事务 ID 和下次分配事务 ID），"
        "根据可见性规则沿版本链判断哪个版本对当前事务可见，从而在不阻塞写事务的情况下读到一致性快照。",
        ["多版本并发控制、读写不互斥", "隐藏字段：事务 ID 与回滚指针", "undo log 维护版本链", "ReadView 快照与可见性判断", "快照读不加锁提高并发"],
        "每行存事务 ID 与回滚指针 → undo log 串版本链 → ReadView 判断版本可见性 → 读写互不阻塞",
    ),
    _q(
        "什么是虚拟内存？常见的页面置换算法有哪些？",
        "虚拟内存为每个进程提供独立、连续且远大于物理内存的虚拟地址空间，通过页表把虚拟页映射到物理页框，"
        "实现地址空间隔离、内存保护和物理内存按需分页调度。访问的页不在内存时触发缺页中断，若内存满则需页面置换。"
        "常见算法包括：FIFO 先进先出（可能产生 Belady 异常）、OPT 最优置换（理论下界，换出未来最晚用到的页）、"
        "LRU 最近最少使用（利用局部性原理，换出最久未访问的页）、Clock 时钟置换（LRU 的低开销近似实现）。",
        ["虚拟地址空间隔离与按需分页映射", "缺页中断触发调页与置换", "FIFO 可能 Belady 异常", "LRU 最近最少使用（局部性原理）", "OPT 最优算法与时钟 Clock 近似"],
        "虚拟地址隔离 + 页表映射 + 缺页中断；算法：FIFO、OPT、LRU（局部性）、Clock",
    ),
    _q(
        "进程间通信（IPC）有哪些方式？各有什么特点？",
        "常见 IPC 方式有：管道（匿名管道用于父子等有亲缘关系的进程半双工通信，命名管道可用于无关进程）；"
        "消息队列（内核维护的消息链表，按类型收发消息，有结构化格式）；"
        "共享内存（多个进程映射同一块物理内存，数据无需拷贝所以速度最快，但必须配合信号量或互斥锁做同步）；"
        "信号量（主要用于进程间互斥与同步而非传输大量数据）；套接字 Socket（可用于同一台机器也可跨网络主机通信，是分布式通信基础）；信号 Signal（内核通知进程异步事件）。",
        ["管道（匿名/命名、半双工字节流）", "消息队列（按类型收发结构化消息）", "共享内存（最快但需配合同步）", "套接字 Socket（支持跨主机网络）", "信号与信号量（通知与同步）"],
        "管道、消息队列、共享内存（最快+要加同步）、Socket（跨网络）、信号量管同步",
    ),
    _q(
        "如何预防死锁？银行家算法的核心思路是什么？",
        "死锁预防通过静态破坏四个必要条件之一实现：例如资源一次性分配破坏占有并等待、允许资源抢占破坏不可剥夺、"
        "给资源编号并要求按升序申请破坏循环等待（最常用、最实用）。"
        "死锁避免则采用银行家算法：系统先维护可用资源 Available、最大需求 Max、已分配 Allocation 和剩余需求 Need 矩阵。"
        "当进程提出资源请求时先进行试探性分配，然后执行安全性算法检查是否存在一个安全执行序列（能找到至少一种顺序让剩余进程依次获得足够资源并运行完毕）。"
        "只有存在安全序列才真正分配，否则让进程等待，使系统始终处于安全状态从而避免死锁。",
        ["破坏四个必要条件（常用资源按序分配破坏循环等待）", "银行家算法用于死锁避免", "Available/Max/Allocation/Need 矩阵", "安全性检查：试探分配后寻找安全序列", "无安全序列则拒绝分配让进程等待"],
        "预防=破坏四条件（按序申请破环路）；避免=银行家算法试探分配 + 安全性序列检查",
    ),
    _q(
        "快速排序的基本原理是什么？平均与最坏时间复杂度是多少？如何优化最坏情况？",
        "快速排序采用分治思想：每次从序列中选取一个基准元素 pivot，通过一趟划分把比 pivot 小的元素放到左边、比它大的放到右边，"
        "pivot 落到最终正确位置，然后递归地对左右子序列重复该过程直到子序列长度为 1。",
        ["分治思想：选 pivot 并划分左右区间", "平均时间复杂度 O(n log n)", "最坏退化成 O(n^2)（如有序数组选端点）", "随机选 pivot 或三数取中法优化", "空间复杂度 O(log n) 且是不稳定排序"],
        "分治选枢轴划分；平均 O(n log n)、最坏 O(n²)；随机枢轴/三数取中优化；不稳定排序",
    ),
    _q(
        "什么是多态？在 C++ 或 Java 中动态多态是如何实现的？",
        "多态指同一接口或方法调用在不同对象上表现出不同的行为，允许用父类类型引用指向子类对象并调用子类重写后的方法，提高程序可扩展性。"
        "多态分为编译期多态（静态绑定，如函数重载、模板泛型）和运行期多态（动态绑定，如虚函数重写）。",
        ["多态定义：同一接口不同实现行为", "静态多态：重载/编译期绑定", "动态多态：继承加虚函数重写、运行时绑定", "虚函数表 vtable 与虚指针 vptr 机制", "优点：解耦与扩展性、符合开闭原则"],
        "同一接口不同行为；静态重载 vs 动态重写；动态靠虚函数表 vtable/vptr 运行时查表调用",
    ),
    _q(
        "简述 OSI 七层模型与 TCP/IP 四层模型，并说出各层核心协议或设备。",
        "OSI 七层模型自下而上是：物理层、数据链路层、网络层、传输层、会话层、表示层、应用层。"
        "TCP/IP 四层模型自下而上是：网络接口层（对应物理层和数据链路层）、网际层（网络层）、传输层、应用层（合并会话、表示、应用三层）。"
        "各层典型协议与设备：数据链路层有以太网协议与交换机，网络层有 IP、ICMP、ARP 与路由器，"
        "传输层有 TCP（可靠面向连接）和 UDP（无连接低延迟），应用层有 HTTP、HTTPS、DNS、FTP、SMTP 等。",
        ["OSI 七层：物理/链路/网络/传输/会话/表示/应用", "TCP/IP 四层划分与 OSI 对应关系", "网络层 IP/ARP/ICMP 与路由器", "传输层 TCP 与 UDP 的区别", "应用层 HTTP/DNS 等常见协议"],
        "物理-链路-网络-传输-会话-表示-应用；IP/ARP 在网络层，TCP/UDP 在传输层，HTTP/DNS 在应用层",
    ),
    _q(
        "什么是机器学习中的过拟合？有哪些常用缓解方法？",
        "过拟合指模型在训练集上表现很好、误差很小，但在未见过的测试集上表现明显变差，本质上是学到了训练数据中的噪声与局部偶然特征而非普适规律，泛化能力不足。"
        "产生原因通常是模型复杂度过高、训练样本太少、特征噪声过多或训练轮数过度。",
        ["定义：训练集好而测试集差、泛化能力差", "成因：模型太复杂/数据太少/训练过久", "数据层面：扩充数据、数据增强、清洗", "正则化：L1/L2 惩罚项、Dropout 随机失活", "交叉验证调参、Early Stopping 早停、简化模型"],
        "背题背到噪声、测试就垮；补数据、加 L1/L2 或 Dropout 正则、Early Stopping 早停",
    ),
    _q(
        "简述神经网络反向传播算法的基本工作流程。",
        "反向传播是训练神经网络的梯度计算算法，基于链式法则高效计算损失函数对各层参数的偏导数，配合梯度下降更新参数。"
        "第一步前向传播：输入样本依次经过各隐藏层线性变换与激活函数得到预测输出 y_hat。"
        "第二步计算损失：用损失函数（如交叉熵或均方误差）比较预测值与真实标签得到标量损失 L。"
        "第三步反向求梯度：从输出层开始利用链式法则逐层回传误差项 delta，计算损失对每一层权重 W 和偏置 b 的梯度。"
        "第四步参数更新：用优化器（如 SGD、Adam）按学习率乘以梯度的反方向更新所有参数。不断重复前向与反向过程直至损失收敛。",
        ["前向传播计算预测输出", "损失函数衡量预测与标签差距", "链式法则从后往前求各层梯度", "梯度下降更新权重与偏置", "迭代训练直至收敛、学习率设置重要"],
        "前向算预测 → 算 Loss → 链式法则倒推各层梯度 → 梯度下降更新 W/b → 循环至收敛",
    ),
    _q(
        "什么是大语言模型的「幻觉」现象？在工程上如何缓解？",
        "幻觉指大模型生成看似语言流畅、逻辑通顺，但实际上与事实不符、虚构不存在的事实、文献、代码接口或与用户输入矛盾的内容。"
        "根本原因在于大模型本质是基于概率预测下一个 Token 的统计模型，训练数据本身包含噪声与错误，且模型缺乏对真实世界知识的实时核验机制。",
        ["定义：流畅但与事实不符或虚构内容", "成因：概率预测机制与训练数据噪声/过时", "RAG 检索增强：外挂权威知识库提供事实依据", "Prompt 约束：要求引用出处、不知道就说不知道", "后处理校验：规则/事实核查模型验证与人工兜底"],
        "本质是概率续写缺事实约束；工程上用 RAG 查库给依据 + 要求溯源 + 规则校验兜底",
    ),
    _q(
        "作为计算机专业学生，你认为把 AI 大模型引入传统软件系统时需要重点考虑哪些问题？",
        "这是一道开放综合题，可从场景价值、效果评估、工程稳定性、性能成本与安全隐私五个维度回答："
        "第一，明确场景价值与边界，大模型适合语义理解、文本归纳与交互生成，确定性计算与严格账务逻辑仍应交给传统代码；"
        "第二，建立评测闭环，构建覆盖典型场景与对抗样本的测试集，持续追踪准确率、召回率与错误案例；"
        "第三，工程可靠性兜底，模型输出需用 JSON Schema 等结构化约束加业务护栏校验，模型超时或幻觉时有确定性规则兜底降级；"
        "第四，响应延迟与推理成本权衡，采用流式输出、小模型与大模型分级调度；"
        "第五，隐私与数据安全，涉及个人敏感数据或本地离线场景优先考虑本地小模型部署、数据不出本机。",
        ["场景匹配：生成与语义用大模型、精确逻辑用代码", "评测闭环：测试集指标与 bad case 复盘", "可靠性：结构化 Schema 约束 + 规则兜底降级", "性能成本：流式输出、大小模型分级", "隐私安全：敏感数据本地化与最小化上传"],
        "场景选对 → 建评测集 → Schema 加护栏加规则兜底 → 控延迟成本 → 守隐私安全",
    ),
]

# 修正第 14、15、17、19 题：把分点答案合并成完整段落便于判分与用户对照参考
CS_QUESTIONS[13]["ref_answer"] += (
    "快速排序平均时间复杂度为 O(n log n)，在序列已有序且每次固定选端点为枢轴时最坏退化到 O(n^2)。"
    "优化方式包括随机选取枢轴、三数取中或三数随机取中、三路快排处理大量重复元素，以及对小区间子序列改用插入排序。"
)
CS_QUESTIONS[14]["ref_answer"] += (
    "C++ 中运行期多态依靠虚函数表（vtable）和对象内的虚指针（vptr）实现：每个含虚函数的类维护一张虚函数地址表，"
    "对象保存指向该表的指针，通过基类指针调用虚函数时在运行时查表找到子类实际函数地址完成动态绑定。Java 中通过方法重写（override）与 JVM 动态分派（invokevirtual）实现。"
)
CS_QUESTIONS[16]["ref_answer"] += (
    "常用缓解方法包括：从数据层面扩充训练样本、数据增强、清洗噪声标签；"
    "从模型与训练层面降低模型复杂度、添加 L1/L2 正则化项、使用 Dropout 随机失活神经元、提前停止训练（Early Stopping）；"
    "以及使用交叉验证选择超参数，保证模型学到可泛化的规律。"
)
CS_QUESTIONS[18]["ref_answer"] += (
    "工程上的核心缓解手段是 RAG 检索增强生成：先从权威外部知识库检索相关真实文档片段作为上下文依据，再让模型基于给定材料作答并要求引用出处；"
    "同时在提示词中约束模型“不知道就明确说不知道”，并对关键输出做规则校验、事实一致性核查或人工复核兜底。"
)

MAOGAI_QUESTIONS: list[dict[str, Any]] = [
    _q(
        "简述实践与认识的辩证关系。",
        "实践是认识的基础，对认识起决定作用：实践是认识的来源、认识发展的动力、认识的目的，也是检验认识真理性的唯一标准。"
        "认识对实践具有能动的反作用：正确的认识、科学的理论对实践具有积极的指导促进作用；错误的认识则会把实践引向歧途。",
        ["实践是认识的来源", "实践是认识发展的动力", "实践是检验真理的唯一标准（和认识的目的）", "认识对实践具有能动反作用（正确促进、错误阻碍）"],
        "实践决定认识：来源、动力、目的、唯一检验标准；认识反作用实践：正确指导、错误误导",
    ),
    _q(
        "简述矛盾的普遍性与特殊性的辩证关系及其方法论意义。",
        "矛盾的普遍性是指矛盾存在于一切事物的发展过程中，每一事物的发展过程自始至终存在矛盾运动；矛盾的特殊性是指各个具体事物的矛盾及每一矛盾的各个方面都有其特点。"
        "二者相互联结：普遍性寓于特殊性之中并通过特殊性表现出来，特殊性包含普遍性，二者在一定条件下可以相互转化。",
        ["矛盾普遍性：事事有矛盾、时时有矛盾", "矛盾特殊性：不同事物、不同阶段、不同方面各有特点", "相互联结：普遍性寓于特殊性之中", "方法论：具体问题具体分析（马克思主义活的灵魂）", "坚持矛盾普遍性与特殊性、共性与个性的具体历史统一"],
        "普遍性=共性普遍存在，特殊性=个性各有特点；共性寓于个性中；方法论核心：具体问题具体分析",
    ),
    _q(
        "简述量变和质变的辩证关系及其方法论启示。",
        "量变是事物数量的增减和场所的变更，是渐进的、不显著的变化；质变是事物根本性质的变化，是突破度的飞跃。"
        "量变是质变的必要准备，质变是量变的必然结果；质变又为新的量变开辟道路，使事物在新质的基础上开始新的量变，事物发展就是量变与质变的循环往复。",
        ["量变定义：数量增减、渐进不显著", "质变定义：根本性质变化、突破度的飞跃", "量变是质变的必要准备", "质变是量变的必然结果并为新量变开辟道路", "方法论：重视量的积累、适时促成飞跃、坚持适度原则"],
        "量变积累（必要准备）到突破度就质变（必然结果）；启示：重积累、抓时机、守适度",
    ),
    _q(
        "简述人民群众在历史发展中的作用。",
        "人民群众是历史的创造者，是历史发展和社会进步的主体力量。",
        ["人民群众是物质财富的创造者", "人民群众是社会精神财富的创造者", "人民群众是社会变革的决定力量", "人民群众创造历史受一定社会历史条件制约", "坚持群众观点与群众路线"],
        "三个创造者：物质财富、精神财富、社会变革决定力量；方法论：群众观点与群众路线",
    ),
    _q(
        "简述新质生产力的核心内涵与主要特征。",
        "新质生产力是创新起主导作用，摆脱传统经济增长方式、生产力发展路径，具有高科技、高效能、高质量特征，符合新发展理念的先进生产力质态。",
        ["创新起主导作用", "高科技、高效能、高质量三大特征", "符合新发展理念的先进生产力质态", "核心是科技创新（特别是原创性、颠覆性科技创新）", "以全要素生产率大幅提升为核心标志"],
        "创新主导 + 高科技高效能高质量 + 先进生产力质态；核心是科技创新，标志是全要素生产率大幅提升",
    ),
    _q(
        "简述中国式现代化的五个中国特色。",
        "中国式现代化是中国共产党领导的社会主义现代化，既有各国现代化的共同特征，更有基于自己国情的中国特色。",
        ["人口规模巨大的现代化", "全体人民共同富裕的现代化", "物质文明和精神文明相协调的现代化", "人与自然和谐共生的现代化", "走和平发展道路的现代化"],
        "五组词：人口规模巨大、共同富裕、两个文明协调、人与自然和谐共生、和平发展",
    ),
    _q(
        "为什么高质量发展是全面建设社会主义现代化国家的首要任务？",
        "高质量发展是创新成为第一动力、协调成为内生特点、绿色成为普遍形态、开放成为必由之路、共享成为根本目的的发展。"
        "发展是党执政兴国的第一要务，没有坚实的物质技术基础就不可能全面建成社会主义现代化强国。",
        ["高质量发展的新发展理念内涵（创新/协调/绿色/开放/共享）", "发展是第一要务，高质量体现发展水平阶段要求", "是解决社会主要矛盾（不平衡不充分发展）的关键", "为现代化建设提供坚实物质技术基础", "建设现代化产业体系、推进科技自立自强"],
        "五大新发展理念定调；破解不平衡不充分矛盾；筑牢现代化物质技术根基",
    ),
    _q(
        "简述全过程人民民主的基本内涵与显著优势。",
        "全过程人民民主是社会主义民主政治的本质属性，是全链条、全方位、全覆盖的民主，是最广泛、最真实、最管用的民主。",
        ["全链条、全方位、全覆盖的民主", "最广泛、最真实、最管用", "人民依法通过各种途径和形式管理国家事务、经济文化事业和社会事务", "把选举民主与协商民主结合起来（协商民主是特有形式）", "贯穿国家政治生活和社会生活各环节"],
        "三个全：全链条全方位全覆盖；三个最：最广泛最真实最管用；选举与协商相结合",
    ),
    _q(
        "作为新时代大学生，谈谈如何坚定文化自信。",
        "文化自信是一个国家、一个民族发展中更基本、更深沉、更持久的力量，是对自身文化价值的充分肯定和积极践行。",
        ["深刻认识中华优秀传统文化的价值（创造性转化、创新性发展）", "继承革命文化、发展社会主义先进文化", "坚持马克思主义指导地位与文化主体性", "理性吸收借鉴人类文明优秀成果（不忘本来、吸收外来、面向未来）", "落实到专业学习、社会实践与网络言行中"],
        "不忘本来（转化创新传统文化）+ 吸收外来（借鉴优秀文明）+ 面向未来（融入专业与行动）",
    ),
    _q(
        "简述社会主义核心价值观在个人层面的价值准则及践行要求。",
        "社会主义核心价值观在国家层面是富强、民主、文明、和谐，在社会层面是自由、平等、公正、法治，在个人层面是爱国、敬业、诚信、友善。",
        ["爱国（热爱祖国、维护国家利益与尊严）", "敬业（立足本职岗位、勤奋踏实尽责）", "诚信（诚实守信、言出必行）", "友善（尊重他人、互助友爱）", "勤学修德明辨笃实，把核心价值观融入日常行动"],
        "个人层面八字：爱国、敬业、诚信、友善；践行靠勤学修德、落实到日常小事",
    ),
    _q(
        "简述实施创新驱动发展战略的重要意义。",
        "创新是引领发展的第一动力，是建设现代化经济体系的战略支撑。",
        ["创新是引领发展的第一动力", "科技创新是提高社会生产力和综合国力的战略支撑", "推动产业结构优化升级、转变经济发展方式", "突破关键核心技术卡脖子问题、实现高水平科技自立自强", "在全球科技竞争中赢得主动"],
        "第一动力 → 战略支撑 → 产业升级方式转变 → 破卡脖子科技自立自强 → 赢国际竞争主动",
    ),
    _q(
        "简述社会主义社会的基本矛盾及其特点。",
        "社会主义社会的基本矛盾仍然是生产力和生产关系之间、经济基础和上层建筑之间的矛盾。",
        ["基本内容不变：生产力与生产关系、经济基础与上层建筑", "基本性质是非对抗性矛盾（不同于阶级对抗矛盾）", "特点：生产关系与生产力、上层建筑与经济基础既相适应又相矛盾", "可以经过社会主义制度本身的自我调整、自我完善不断解决", "改革是社会主义制度的自我完善和发展"],
        "两对基本矛盾仍在；非对抗性、又相适应又相矛盾；靠社会主义自我完善（改革）解决",
    ),
]

ENGLISH_QUESTIONS: list[dict[str, Any]] = [
    _q(
        "Self-introduction: Please briefly introduce yourself for a postgraduate interview.（考研复试英文自我介绍）",
        "Good morning, professors. It is a great honor to be here for this interview. My name is [Name], and I am from [City]. "
        "I majored in Computer Science, and during my undergraduate study I built a solid foundation in programming, data structures and operating systems. "
        "The project I am most proud of is an offline speech assistant, where I was responsible for speech recognition, backend design and performance optimization. "
        "Through this project, I improved my problem-solving skills and developed a strong interest in artificial intelligence. "
        "I am eager to continue my study in your program because I want to explore deeper research and contribute to meaningful projects. Thank you.",
        ["Greeting and gratitude to professors", "Name, hometown and major", "Solid foundation in core courses", "Most proud project and responsibilities", "Skills gained and research motivation", "Future study plan and polite closing"],
        "Greeting → Name & Major → Core courses → Proud project → Skills & motivation → Future plan & Thanks",
    ),
    _q(
        "Why do you want to pursue a master's degree?（你为什么想读研？）",
        "There are three main reasons for my choice. First, I am genuinely passionate about computer science and want to deepen my theoretical knowledge. "
        "Second, during my undergraduate projects I realized that solving complex engineering problems requires stronger research ability and systematic training. "
        "Third, postgraduate study provides a better platform with experienced supervisors and academic resources to turn ideas into real innovation. "
        "In the long term, I hope to become a professional engineer or researcher who can create practical value for society.",
        ["Genuine interest in the field", "Need for deeper theory and research ability", "Limits of undergraduate experience", "Better academic platform and mentors", "Long-term career or research goal"],
        "Interest → Need for theory & research skills → Better platform → Long-term goal",
    ),
    _q(
        "What are your strengths and weaknesses?（你的优点和缺点是什么？）",
        "My biggest strength is persistence and self-discipline. When I meet a difficult technical bug, I keep investigating the root cause instead of giving up. "
        "I am also a responsible team player who finishes my tasks on time. As for my weakness, I sometimes pay too much attention to details, which may slow down my schedule. "
        "To improve this, I now break tasks into priorities and set time limits for each part so that I can balance quality and efficiency.",
        ["Specific strength with example (persistence/discipline)", "Teamwork or responsibility", "Honest weakness (over-focus on details)", "Concrete improvement action (priorities/time limits)"],
        "Strength + 例子 → 协作责任心 → 诚实缺点（抠细节）→ 改进措施（优先级与限时）",
    ),
    _q(
        "Tell us about your graduation project or favorite course project.（介绍你的项目经历）",
        "My graduation project is an intelligent application designed to solve a practical problem. "
        "In this project, I was mainly responsible for requirement analysis, system architecture design and core module implementation. "
        "The biggest challenge we faced was achieving high accuracy and low response latency at the same time. "
        "To overcome it, I optimized the processing pipeline, tested different algorithms and added fallback strategies. "
        "Finally, the system passed functional tests and worked stably. From this experience, I learned that good engineering is about balancing trade-offs.",
        ["Project topic and goal", "Your specific responsibilities", "Biggest technical challenge", "Concrete solutions and optimization", "Result and lessons learned"],
        "Topic & goal → My role → Biggest challenge → How solved → Result & lesson",
    ),
    _q(
        "What are your plans for postgraduate study if you are admitted?（如果录取，研究生阶段规划）",
        "If I am lucky enough to be admitted, I will make a clear plan for the next three years. "
        "In my first year, I will focus on professional courses, academic English and reading frontier papers to build a strong theoretical base. "
        "In the second year, I hope to join my supervisor's research group actively, write code experiments and try to publish high-quality papers. "
        "In the third year, I will concentrate on completing my master's thesis with solid experiments and clear conclusions, while improving my engineering skills for future career development.",
        ["First year: courses, English and literature reading", "Second year: research group, experiments and papers", "Third year: thesis experiments and defense preparation", "Attitude: proactive communication with supervisor"],
        "研一打基础读文献 → 研二进组做实验发论文 → 研三扎实写毕业论文 → 主动沟通导师",
    ),
    _q(
        "How do you view the impact of Artificial Intelligence (AI) on college students' learning?（怎么看 AI 对大学生学习的影响）",
        "AI has brought both opportunities and challenges to college students. On the positive side, AI tools can explain difficult concepts, help write code and improve learning efficiency. "
        "They act like a personal tutor available 24 hours a day. However, over-reliance on AI may weaken independent thinking and make students skip deep understanding. "
        "In my opinion, we should use AI as an assistant rather than a replacement for our own brain. We must verify AI answers critically and focus on asking good questions.",
        ["Both opportunities and challenges", "Benefit: efficiency, explanation, personal tutor", "Risk: over-reliance weakens independent thinking", "Proper attitude: assistant not replacement", "Critical thinking and verification"],
        "双刃剑 → 利：效率与辅导 → 弊：依赖削弱独立思考 → 态度：当助手不当替身 + 批判核验",
    ),
    _q(
        "Describe a difficulty you overcame during a team project.（描述一次团队合作中克服困难的经历）",
        "Once in a team course project, two members had a serious disagreement about technical architecture, and our progress stopped for three days. "
        "I took the initiative to organize a meeting where everyone could explain their reasons without interruption. "
        "We then listed the pros and cons of each plan and ran small prototypes to compare their performance. "
        "Finally, we agreed on the solution with better data support. This experience taught me that clear communication and facts are better than arguments.",
        ["Situation: team disagreement and blocked progress", "Action: organize open communication meeting", "Method: compare pros/cons and run prototypes", "Outcome: data-supported consensus", "Lesson: communication and facts over arguments"],
        "冲突僵局 → 主动组织沟通会 → 列利弊跑原型对比数据 → 达成共识 → 沟通与事实胜于争论",
    ),
    _q(
        "Why do you choose our university?（为什么选择我们学校？）",
        "There are two main reasons why I sincerely hope to study at your university. First, your university has a strong academic reputation and an excellent faculty in computer science. "
        "I have read some recent papers and research achievements from your laboratories, which match my research interests very well. "
        "Second, the learning atmosphere here is rigorous yet open and innovative, and I believe this environment can push me to grow faster. "
        "I would be truly grateful for the opportunity to study and contribute here.",
        ["Strong academic reputation and faculty", "Research interests match specific labs/papers", "Rigorous and innovative learning atmosphere", "Personal growth and contribution expectation"],
        "学术声誉与师资强 → 导师方向与我兴趣契合（读过论文）→ 学风严谨开放 → 渴望贡献与成长",
    ),
]

REPORT_TEMPLATE_TEXT = """【第1页 封面与痛点引入】
各位老师、各位同学，大家好！今天我们小组汇报的题目是《让每一次开口都不再卡壳——智能耳返教练的设计与实践》。
先请大家回想一个熟悉的场景：下周轮到你做五分钟的课堂汇报，讲稿你背了整整一个晚上，看着课本觉得每句话都特别熟。可是第二天站上讲台，灯光一打，脑子突然一片空白，剩下的三十秒你只想找个地缝钻进去。这就是我们小组一开始最想解决的真实痛点：为什么我们看着书那么熟，合上书却说不出来？因为反复看文字只是被动输入，并没有真正训练大脑在大庭广众之下主动提取记忆的能力。
【第2页 现有方案不足与需求分析】
那现有的工具为什么帮不上忙呢？我们调研了三类常见方案。第一类是纸质书和普通提词器，它们只会把整句原文冷冰冰地展示给你。你一旦瞄了一眼提词器，大脑就彻底放弃思考，变成机械念稿；而且纸质书绝不会在你卡壳的第三秒只递给你一个关键词。第二类是通用录音转文字软件，它只能在你讲完以后给你一大段文字，根本管不了你当下卡在哪里、哪里超时。第三类是在线 AI 陪练网站，它们按次收费，而且要求你把未公开的比赛稿和个人录音上传到云端，很多同学不放心。所以大家真正需要的，是一个懂卡壳、懂分寸、保护隐私的私人口语教练。
【第3页 核心方案与技术实现】
针对这三个痛点，我们设计并实现了耳返教练系统。它的核心逻辑可以概括成三句话：在你顺的时候闭嘴，在你卡的时候只给钩子，在你讲完以后给出铁面无私的数据复盘。技术上我们采用了流式语音识别加多证据讲稿跟踪，能实时定位你讲到了稿子的哪一句。为了防止误报，我们设计了语义卡壳判定和提示阶梯：前六秒先给你思考保护，不轻易打断；超过阈值后，默认只弹出四到八个字的精炼关键词，而不是整句原文。同时我们加入了本地大模型搭档模式，提前把书面长句改写成口语化的钩子提示。此外，声纹门控和回声消除保证旁边同学说话、或者耳机里自己播报的声音，都不会让系统误以为是你开口了。所有语音数据都保存在本机数据库中，完全离线可用。
【第4页 实验结果与应用场景】
光说不练假把式，我们重点看实测效果。在内部模拟评测中，我们把卡壳检出延迟控制在一点五秒左右，同时将提前抢话的误提示率压到了很低水平。更重要的是，针对期末复习，我们把系统升级成了「合书考官」模式：上传老师划的重点后，系统自动拆出每道题的得分点，你口头作答时它按意思判分。漏掉要点时它只弹一个像「互斥」这样的钩子词，十五秒还想不起来才给标准骨架，并自动把错题排进第二天的复习队列。在课堂汇报场景下，「汇报急救室」功能能精确统计你说了多少次「然后」，告诉你哪一段讲得太慢会导致超时，并一键把讲稿压缩到刚刚好的时长。自从在宿舍试用以来，同学的平均练习时长从十分钟不到提升到了每天半个小时以上。
【第5页 总结与展望】
最后总结一下我们的价值。纸质书能陪你阅读，但它不会听你说、不会只给一个关键词提示、更不会帮你追踪哪道题快忘了。未来我们计划引入更精细的语音情绪感知，识别你声音里的紧张程度，在关键时刻给你更沉稳的鼓励。我们的汇报到此结束，感谢各位老师和同学的聆听，恳请大家批评指正！"""


def get_templates() -> list[dict[str, Any]]:
    """返回前端首页「一键题库模板」与场景示例直接可用的模板列表。"""
    return [
        {
            "id": "cs_kaoyan_20",
            "scene": "quiz",
            "title": "计算机考研复试高频 20 问",
            "subtitle": "计组 / 操作系统 / 网络 / 数据库 / 算法高频考点，按得分点给分",
            "badge": "考研复试",
            "accent": "orange",
            "items": CS_QUESTIONS,
            "count": len(CS_QUESTIONS),
        },
        {
            "id": "maogai_must",
            "scene": "quiz",
            "title": "期末思政必背大题包",
            "subtitle": "原理 + 毛概高频闭卷简答，12 道期末大题直接开背",
            "badge": "期末急救",
            "accent": "rose",
            "items": MAOGAI_QUESTIONS,
            "count": len(MAOGAI_QUESTIONS),
        },
        {
            "id": "english_oral",
            "scene": "quiz",
            "title": "四六级口语 & 考研英语问答",
            "subtitle": "8 道英文复试口语高频题，含 4~6 个英文要点与参考骨架",
            "badge": "英语口语",
            "accent": "sage",
            "items": ENGLISH_QUESTIONS,
            "count": len(ENGLISH_QUESTIONS),
        },
        {
            "id": "intro_script_en",
            "scene": "speech",
            "title": "考研复试英文自我介绍稿",
            "subtitle": "2 分钟地道口语版自我介绍，适合传统提词与背诵",
            "badge": "英文稿本",
            "accent": "ink",
            "text": CS_QUESTIONS and ENGLISH_QUESTIONS[0]["ref_answer"].replace("[Name]", "Li Ming").replace("[City]", "Ningbo"),
            "count": 1,
        },
        {
            "id": "report_5min",
            "scene": "clinic",
            "title": "课堂 5 分钟汇报万能模板",
            "subtitle": "痛点 → 现有不足 → 方案 → 结果 → 总结，5 页标准结构",
            "badge": "汇报模板",
            "accent": "orange",
            "text": REPORT_TEMPLATE_TEXT,
            "count": 5,
        },
    ]
