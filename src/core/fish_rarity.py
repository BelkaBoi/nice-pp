"""《星布谷地》鱼类图鉴品质字典与名称归一化。

为渔获统计与钓鱼识别提供稳定的品种品质查询（金色 / 紫色 / 普通），
并内置常见繁简转换与 OCR 易混字纠正。
"""

from __future__ import annotations

import re

RARE_TIERS = ("gold", "purple")

GOLD_FISH_NAMES: frozenset[str] = frozenset(
    {
        "红月雷龙",
        "哲罗鲑",
        "金鳟",
        "红鲑",
        "小盾鳢",
        "暗雷龙",
        "草绳恐龙鱼",
        "蓝翼蓝珍珠",
        "暴君银板",
        "费氏舌鳎",
        "彩虹雷龙",
        "亚东鲑",
        "电光毒药灯",
        "鳇鱼",
        "巨骨舌鱼",
        "鳄雀鳝",
        "银龙鱼",
        "多鳞沙粒魟",
        "白斑狗鱼",
        "黑斑狗鱼",
        "大头蚓鳗",
        "青衣鱼",
        "花尾燕魟",
        "月亮鱼",
        "美丽月蝶鱼",
        "红薄荷神仙鱼",
        "豹纹魟",
        "黄金蝶鱼",
        "黄鳍金枪鱼",
        "虹彩鹦嘴鱼",
        "鞭尾魟",
        "蓝鳍金枪鱼",
        "香拟花鮨",
        "皇帝星斑",
        "彩虹仙女龙鱼",
        "海草龙鱼",
        "翻车鲀",
        "黑斑条尾魟",
        "孔雀鲆",
        "黑鲔",
        "黄金突额隆头鱼",
    }
)

PURPLE_FISH_NAMES: frozenset[str] = frozenset(
    {
        "三色锦鲤",
        "虹鳟",
        "斑腰单孔鲀",
        "金球鲀",
        "一眉道人鱼",
        "红纹刺鳅",
        "玫瑰鿕",
        "太阳鱼",
        "青鳉",
        "阴影钝鲈",
        "白云金丝鱼",
        "黄金鳉",
        "青竹鱼",
        "红绿灯鱼",
        "地图鱼",
        "黑珍珠鱂",
        "帝王三间鱼",
        "红钻吸鳅",
        "鹿斑浅黄锦鲤",
        "彩石鳑鲏",
        "红纹鳜",
        "花鳅",
        "七彩水晶旗",
        "大马哈鱼",
        "池沼公鱼",
        "樱鳟",
        "翡翠斑马鱼",
        "彩虹鱥",
        "闪光银板",
        "糖果斑点鳅",
        "薄荷炫彩灯鱼",
        "伯氏妊丽鱼",
        "雪丽旗鳉",
        "带纹狗鱼",
        "写鲤",
        "黑鱼",
        "蓝唐王鱼",
        "宅泥鱼",
        "黑带软棘鱼",
        "松毬鱼",
        "主刺盖鱼",
        "大黄鱼",
        "花鮨",
        "烛光鱼",
        "黄身海猪鱼",
        "青点鹦嘴鱼",
        "横带唇鱼",
        "甲尻鱼",
        "蓝刺尾鱼",
        "革鲹",
        "红点石斑鱼",
        "四线拉隆鱼",
        "箱鲀",
        "小丑鱼",
        "双带狐狸鱼",
        "角鳎",
        "鳕鱼",
        "虎河鲀",
        "小鳞犬牙鱼",
        "赤魟",
        "云纹蛇鳝",
        "东星斑",
        "帝王鲑",
        "真多棘鳞鲀",
        "半光密光鳃鱼",
        "狮鲆",
        "豹鳎",
        "蓝斑条尾魟",
    }
)

NORMAL_FISH_NAMES: frozenset[str] = frozenset(
    {
        "草鱼",
        "食蚊鱼",
        "青鱼",
        "罗非鱼",
        "彩虹鲷",
        "香鱼",
        "水虎鱼",
        "蛇仔鱼",
        "马口鱼",
        "蓝刀鱼",
        "淡黑镊丽鱼",
        "银鱼",
        "暗纹东方鲀",
        "鲫鱼",
        "淡红墨头鱼",
        "红衫鱼",
        "金翅雀鲷",
        "银鲳",
        "沙丁鱼",
        "蓝带荷包鱼",
        "鲑鱼",
        "小黄鱼",
        "鳀鱼",
        "遮目鱼",
        "潜水艇河鲀",
        "多宝鱼",
        "裸胸鳝",
        "弓纹刺盖鱼",
        "大牙斑鲆",
        "黄脚立",
        "角扳机鲀",
        "老虎斑",
        "云果的草鱼",
    }
)

EXTRA_FISH_NAMES: frozenset[str] = frozenset(
    {
        "乌鲳",
        "军鱼",
        "副金翅雀鲷",
        "叉斑锉鳞鲀",
        "大盖巨脂鲤",
        "巴卡雷龙",
        "带纹矛耙丽鱼",
        "斑纹南犁头鳐",
        "月锉鳞鲀",
        "条纹花高鳉",
        "柴鱼",
        "波纹裸胸鳝",
        "满天星黑白魟",
        "火兔灯鱼",
        "珠樱鮨",
        "电鳗",
        "白胸刺尾鱼",
        "短线蚓鳗",
        "红尾扳机鲀",
        "红尾鲇",
        "纹带拟花鮨",
        "细点石斑鱼",
        "美丽小条鳅",
        "美丽新异鳉",
        "翘嘴鱼",
        "胭脂水虎鱼",
        "蓝灯鱼",
        "血斑雷龙",
        "血红宝石鲷",
        "过山鲫",
        "迷你灯鱼",
        "透红小丑鱼",
        "金鲳",
        "金黄突额隆头鱼",
        "金龙鱼",
        "钻石彩虹鲫",
        "阿氏锉鳞鲀",
        "鲯鳅",
        "鸳鸯鮨",
        "黄尾鰤",
        "黄金鲀",
        "龙趸",
    }
)

# Official English names for known species (collected from the public Petit Planet wiki/guides).
ENGLISH_GOLD_FISH_NAMES: frozenset[str] = frozenset(
    {
        "Redmoon Snakehead",
        "Taimen",
        "Golden Rainbow Trout",
        "Sockeye Salmon",
        "Dwarf Snakehead",
        "Obscure Snakehead",
        "Ropefish",
        "Blue Neon Cichlid",
        "River Tonguesole",
        "Kaluga",
        "Arapaima",
        "Alligator Gar",
        "Silver Arowana",
        "Whitespotted Pike",
        "Blackspotted Pike",
        "Longtail Butterfly Ray",
        "Leopard Whipray",
        "Moonfish",
        "Peppermint Angelfish",
        "Yellowfin Tuna",
        "Rainbow Parrotfish",
        "Whiptail Stingray",
        "Bluefin Tuna",
        "Ocean Sunfish",
        "Peacock Flounder",
    }
)

ENGLISH_PURPLE_FISH_NAMES: frozenset[str] = frozenset(
    {
        "Calico Koi",
        "Rainbow Trout",
        "Target Puffer",
        "Golden Puffer",
        "Red-Line Torpedo Barb",
        "Fire Eel",
        "Rose Danio",
        "Bluegill",
        "Rice Fish",
        "Shadow Bass",
        "White Cloud Minnow",
        "Golden Wonder Killifish",
        "Neon Tetra",
        "Oscar",
        "Speckled Peacock Bass",
        "Yellow Dappled Koi",
        "Light's Bitterling",
        "Spined Loach",
        "Chum Salmon",
        "Pond Smelt",
        "Cherry Salmon",
        "Rainbow Shiner",
        "Gold Leopard Dojo Loach",
        "Mint Tetra",
        "Burton's Mouthbrooder",
        "Shiro Utsuri Koi",
        "Giant Snakehead",
        "Golden Pinecone Fish",
        "Emperor Angelfish",
        "Large Yellow Croaker",
        "Spiny Hatchetfish",
        "Canary Wrasse",
        "Regal Angelfish",
        "Leatherjacket Fish",
        "Four-Line Wrasse",
        "Yellow Boxfish",
        "Clownfish",
        "Cod",
        "Tiger Puffer",
        "Smallscale Toothfish",
        "Red Stingray",
        "Snowflake Moray",
        "Leopard Coral Grouper",
        "King Salmon",
        "Orangeside Triggerfish",
        "Half-And-Half Chromis",
        "Bluespotted Ribbontail Ray",
        "Red Hind",
        "Blue Trim Parrotfish",
        "Blue Tang",
        "Regal Tang",
    }
)

ENGLISH_NORMAL_FISH_NAMES: frozenset[str] = frozenset(
    {
        "Grass Carp",
        "Mosquitofish",
        "Black Carp",
        "Black Tilapia",
        "Red Tilapia",
        "Sweetfish",
        "Piranha",
        "Eel Loach",
        "Hooksnout Carp",
        "Sharpbelly",
        "Noodlefish",
        "Obscure Pufferfish",
        "Goldfish",
        "Red Garra",
        "Silver Pomfret",
        "Sardine",
        "Bay Salmon",
        "Small Yellow Croaker",
        "Anchovy",
        "Milkfish",
        "Turbot",
        "Gray Angelfish",
        "Largetooth Flounder",
        "Yellowfin Seabream",
        "Brown-Marbled Grouper",
        "Yunguo's Grass Carp",
    }
)

ENGLISH_FISH_NAMES: frozenset[str] = (
    ENGLISH_GOLD_FISH_NAMES | ENGLISH_PURPLE_FISH_NAMES | ENGLISH_NORMAL_FISH_NAMES
)
_ENGLISH_CANONICAL: dict[str, str] = {name.casefold(): name for name in ENGLISH_FISH_NAMES}

ALL_KNOWN_FISH_NAMES: frozenset[str] = (
    GOLD_FISH_NAMES
    | PURPLE_FISH_NAMES
    | NORMAL_FISH_NAMES
    | EXTRA_FISH_NAMES
    | ENGLISH_FISH_NAMES
)

_TRAD_TO_SIMP = str.maketrans(
    {
        "魚": "鱼",
        "鮭": "鲑",
        "鯧": "鲳",
        "鱒": "鳟",
        "鯉": "鲤",
        "鱸": "鲈",
        "鰻": "鳗",
        "鰍": "鳅",
        "鮪": "鲔",
        "鯛": "鲷",
        "鱖": "鳜",
        "鱈": "鳕",
        "鯽": "鲫",
        "鱔": "鳝",
        "鰉": "鳇",
        "鰭": "鳍",
        "紅": "红",
        "藍": "蓝",
        "黃": "黄",
        "銀": "银",
        "東": "东",
        "雲": "云",
        "紋": "纹",
        "龍": "龙",
        "鱷": "鳄",
        "帶": "带",
        "麗": "丽",
        "點": "点",
        "線": "线",
        "鱗": "鳞",
        "雙": "双",
        "條": "条",
        "頭": "头",
        "體": "体",
        "烏": "乌",
        "鰣": "鲥",
        "槍": "枪",
    }
)

_OCR_FISH_ALIASES: dict[str, str] = {
    "赤红": "赤魟",
    "花尾燕红": "花尾燕魟",
    "豹纹红": "豹纹魟",
    "鞭尾红": "鞭尾魟",
    "黑斑条尾红": "黑斑条尾魟",
    "蓝斑条尾红": "蓝斑条尾魟",
    "多鳞沙粒红": "多鳞沙粒魟",
    "虎河豚": "虎河鲀",
    "翻车豚": "翻车鲀",
    "金球豚": "金球鲀",
    "箱豚": "箱鲀",
    "斑腰单孔豚": "斑腰单孔鲀",
    "真多棘鳞豚": "真多棘鳞鲀",
    "暗纹东方豚": "暗纹东方鲀",
    "角扳机豚": "角扳机鲀",
    "潜水艇河豚": "潜水艇河鲀",
    "松球鱼": "松毬鱼",
    "黑珍珠鳉": "黑珍珠鱂",
    "红杉鱼": "红衫鱼",
    "玫瑰䰾": "玫瑰鿕",
    "玫瑰鲃": "玫瑰鿕",
}


def normalize_fish_lookup_name(name: str | None) -> str:
    """将鱼名归一化用于品质检索，不改动展示用名称。"""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    if cleaned in GOLD_FISH_NAMES or cleaned in PURPLE_FISH_NAMES or cleaned in NORMAL_FISH_NAMES:
        return cleaned
    if cleaned in ENGLISH_FISH_NAMES:
        return cleaned
    simplified = cleaned.translate(_TRAD_TO_SIMP)
    alias = _OCR_FISH_ALIASES.get(simplified)
    if alias:
        return alias
    canonical = _ENGLISH_CANONICAL.get(re.sub(r"\s+", " ", simplified).casefold())
    return canonical if canonical else simplified


def lookup_species_rarity(name: str | None) -> str | None:
    """返回已知鱼种的固定品质（``gold`` / ``purple`` / ``normal``），未知返回 ``None``。"""
    key = normalize_fish_lookup_name(name)
    if not key:
        return None
    if key in GOLD_FISH_NAMES or key in ENGLISH_GOLD_FISH_NAMES:
        return "gold"
    if key in PURPLE_FISH_NAMES or key in ENGLISH_PURPLE_FISH_NAMES:
        return "purple"
    if key in NORMAL_FISH_NAMES or key in ENGLISH_NORMAL_FISH_NAMES:
        return "normal"
    return None


def resolve_fish_rarity(name: str | None, observed_rarity: str | None = None) -> str | None:
    """解析鱼类的稀有品质（``gold`` / ``purple`` 或 ``None``）。

    已知鱼种以图鉴固有品质为准，防止水面反光误判普通鱼；
    未收录的新鱼种回退使用运行期气泡色卡识别结果。
    """
    species_rarity = lookup_species_rarity(name)
    if species_rarity in RARE_TIERS:
        return species_rarity
    if species_rarity == "normal":
        return None
    obs = str(observed_rarity or "").strip().lower()
    if obs in RARE_TIERS:
        return obs
    return None
