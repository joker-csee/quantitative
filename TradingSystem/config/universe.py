"""Stock universe definitions for A-share indices and ETF lists."""

# Key A-share index constituent codes
# (akshare index_stock_cons codes)
INDEX_CODES = {
    "hs300": "000300",    # 沪深300
    "zz500": "000905",    # 中证500
    "zz1000": "000852",   # 中证1000
    "sz50": "000016",     # 上证50
    "cyb50": "399673",    # 创业板50
    "kc50": "000688",     # 科创50
}

# Liquid ETF universe for ETF rotation strategy
# Format: (code, name, category)
ETF_UNIVERSE = [
    # Broad market (宽基)
    ("510300", "沪深300ETF", "broad"),
    ("510500", "中证500ETF", "broad"),
    ("159915", "创业板ETF", "broad"),
    ("588000", "科创50ETF", "broad"),
    ("510050", "上证50ETF", "broad"),
    ("512100", "中证1000ETF", "broad"),
    # Sector / theme (行业/主题)
    ("512880", "证券ETF", "sector"),
    ("512480", "半导体ETF", "sector"),
    ("159995", "芯片ETF", "sector"),
    ("515790", "光伏ETF", "sector"),
    ("512010", "医药ETF", "sector"),
    ("159928", "消费ETF", "sector"),
    ("512690", "酒ETF", "sector"),
    ("512660", "军工ETF", "sector"),
    ("512800", "银行ETF", "sector"),
    # Style / factor (风格)
    ("510880", "红利ETF", "style"),
    ("159905", "深红利ETF", "style"),
    ("515180", "红利低波ETF", "style"),
    # Risk-off / safe haven (避险)
    ("511010", "国债ETF", "bond"),
    ("511260", "10年国债ETF", "bond"),
    ("511880", "银华日利ETF", "money_market"),
    # Overseas diversification
    ("513100", "纳指ETF", "overseas"),
    ("513500", "标普500ETF", "overseas"),
]

# ETF code -> name mapping
ETF_NAMES = {code: name for code, name, _ in ETF_UNIVERSE}
ETF_CATEGORIES = {code: cat for code, _, cat in ETF_UNIVERSE}
