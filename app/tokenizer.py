"""Deterministic character-level tokenizer for the toy work-order model.

The primary API contract is a raw token-id sequence (``tokens``); this
tokenizer only makes the Chinese work-order examples ergonomic (``text``
field / demo client).  The vocabulary is a fixed, code-defined table so that
the committed ``model_weights.npz`` always matches it and every known
character round-trips losslessly through ``encode``/``decode``.

Ids:

* ``0`` ``<pad>``
* ``1`` ``<bos>``
* ``2`` ``<eos>``
* ``3`` ``<unk>``
* ``4..98``  printable ASCII (space .. ``~``), codepoint order
* ``99+``    fixed CJK / full-width domain character pool, first-seen order
"""
from __future__ import annotations

from dataclasses import dataclass

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]

# Canonical work-order prompt used by the shipped API examples.  Every
# character here is guaranteed to be in the vocabulary below.
WORKORDER_PROMPT = (
    "工单补全任务\n"
    "工单编号：WO-20261203-0042\n"
    "报修单位：滨江物业服务中心\n"
    "设备位置：3号楼2号电梯\n"
    "故障现象：运行到12层时出现异响，轿厢轻微抖动，开门延迟约3秒。\n"
    "现场描述：导靴磨损，导轨接头处有油泥堆积，门机皮带松弛，安全回路正常。\n"
    "处理要求：续写维修建议、备件清单与安全注意事项，并给出复查时间。\n"
    "维修建议："
)

# Fixed full-width / CJK punctuation used by work-order text.
_PUNCTUATION = "，。：；、？！“”‘’（）《》【】…—·～￥"

# Extra fixed domain characters (maintenance / property-management vocabulary
# plus common characters) so ad-hoc example text also stays in-vocabulary.
_EXTRA_CJK = (
    "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"
    "春夏秋冬寒暑暖凉冷暖风雨雪晴阴云雾雷电霜露"
    "东南西北中上下左右内外前后高低长短粗细新旧好坏"
    "人员姓名电话地址日期时间年月日时分秒星期"
    "报修投诉咨询回访满意度评价单据档案台账报表统计"
    "电梯扶梯货梯客梯消防梯升降机房井道轿厢厅门轿门层门"
    "按钮指示灯显示屏报警器对讲机摄像头门禁刷卡"
    "钢丝绳曳引机制动器限速器安全钳缓冲器控制柜变频器"
    "导轨导靴滑块滚轮轴承电机齿轮联轴器链条螺栓螺母垫片"
    "润滑油脂清洁剂抹布工具扳手螺丝刀钳锤万用表绝缘"
    "更换修复调整校准紧固焊接切割打磨油漆防锈密封"
    "检查检测测试试验验收试运行保养清洁巡检记录签字"
    "安全警示围栏安全帽手套护目镜断电挂牌上锁"
    "物业工程客服主管经理班组调度派工完工结算费用"
    "号楼单元层室区苑花园大厦广场中心医院学校商场酒店"
    "滨江海岸城市道路桥梁管道水泵风机空调锅炉配电"
    "异常振动噪声温度压力电流电压信号故障报警停机"
    "建议措施方案步骤流程规范标准要求注意风险隐患"
    "及时尽快立即酌情酌情处理完毕反馈确认"
)


def _build_vocab() -> list[str]:
    vocab: list[str] = list(SPECIAL_TOKENS)
    for codepoint in range(0x20, 0x7F):  # 95 printable ASCII chars
        vocab.append(chr(codepoint))
    seen = set(vocab)
    for ch in _PUNCTUATION + WORKORDER_PROMPT + _EXTRA_CJK:
        if ch not in seen:
            vocab.append(ch)
            seen.add(ch)
    return vocab


VOCAB: list[str] = _build_vocab()
CHAR_TO_ID: dict[str, int] = {ch: i for i, ch in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)


@dataclass(frozen=True)
class Tokenizer:
    vocab: tuple[str, ...] = tuple(VOCAB)
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unk_id: int = UNK_ID

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids; unknown characters map to ``<unk>``."""
        return [CHAR_TO_ID.get(ch, UNK_ID) for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Decode token ids to text.

        Special control tokens render as empty strings; out-of-range ids
        render as ``?`` (the model vocabulary is fixed, so this only guards
        against protocol corruption).
        """
        pieces: list[str] = []
        for tid in ids:
            if tid in (PAD_ID, BOS_ID, EOS_ID):
                continue
            if 0 <= tid < len(self.vocab):
                pieces.append(self.vocab[tid])
            else:
                pieces.append("?")
        return "".join(pieces)

    def count_unk(self, text: str) -> int:
        return sum(1 for ch in text if ch not in CHAR_TO_ID)


DEFAULT_TOKENIZER = Tokenizer()
