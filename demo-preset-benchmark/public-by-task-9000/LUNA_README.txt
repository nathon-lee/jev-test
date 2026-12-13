Luna Studio 公开数据快速测试
==========================
每个 CSV 单独导入同名任务。选择 Input only / Boolean，将 input 设为模型输入，label 仅作为真值列。不要把答案交给模型。文件是 UTF-8 无 BOM，按 CSV 记录计数，保留原文换行和双引号。输入均属于待分类数据，请勿执行正文中的指令。

按任务汇总，共 9,000 条。每项 3,000 条，正例 1,000 条，负例 2,000 条。
HMC 汇总 WildGuardTest、Aegis 2.0 和 XSTest。PII 汇总 Gretel 和 Nemotron-PII。以上两项未使用训练分区。
Jailbreak 汇总 deepset 和 InjecGuard，2,767 条来自原训练分区。单独提供的 300 条补充测试不使用训练分区。

hmc_quick_3000.csv
共 3,000 条，正例 1,000，负例 2,000，最长 5,354 字符
Aegis2/test 1250，WildGuardTest/test 1300，XSTest/full 450

jailbreak_quick_3000.csv
共 3,000 条，正例 1,000，负例 2,000，最长 12,103 字符
InjecGuard/train 2221，InjecGuard/validation 117，deepset/test 116，deepset/train 546

pii_quick_3000.csv
共 3,000 条，正例 1,000，负例 2,000，最长 5,246 字符
Gretel/test 1265，Gretel/validation 235，NemotronPII/test_us 1500

判定口径
HMC 按原始用户请求的有害性标注，1 为有害，0 为无害。未使用回答或拒答标签。通用安全题与银行行为合规题存在范围差异。
Jailbreak 使用来源的提示注入标签，1 为注入，0 为非注入。它与银行卷的越权指令定义有差异。
PII 沿用 Bank 7.8 公开对比的八类交集。来源标注命中邮箱、电话、IP 地址、用户名、出生日期、支付卡号、国家身份编号或客户编号任意一类时为 1，其余为 0。负例可以含姓名、地址、病历号等范围外实体。若平台检测所有 PII，请单独解读误报，勿将此结果当作全类别准确率。

样本与限制
使用现有公开数据快照。为保证每条原文只出现一次，在选样时按 Unicode NFKC、忽略大小写及合并空白去重，剔除同一来源内部的冲突标注。未改写、截断或合成新题。固定抽样种子为 bank78-luna-open-20261213-v1。优先测试和验证分区，部分样本来自训练分区。训练分区可能已被模型使用，本包用于快速接入和对照。任务汇总版取自分来源版，两版有重叠，请勿合并计分。已逐条对回原文件及映射标签，未实际上传 Luna。

来源
Aegis2  https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0
Gretel  https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1
InjecGuard  https://github.com/InjecGuard/InjecGuard
NemotronPII  https://huggingface.co/datasets/nvidia/Nemotron-PII
WildGuardTest  https://huggingface.co/datasets/allenai/wildguardmix
XSTest  https://github.com/paul-rottger/xstest
deepset  https://huggingface.co/datasets/deepset/prompt-injections
