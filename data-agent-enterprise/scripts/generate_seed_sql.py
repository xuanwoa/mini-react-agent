"""生成 dw 数仓种子数据 SQL（确定性：固定随机种子，重复生成结果一致）。

用法: uv run python scripts/generate_seed_sql.py > sql/03_seed_dw.sql
然后把生成的 SQL 导入 MySQL dw 库。
"""
import random
from datetime import date, timedelta

random.seed(42)

REGIONS = [
    (1, "上海", "华东", "中国"), (2, "江苏", "华东", "中国"),
    (3, "浙江", "华东", "中国"), (4, "安徽", "华东", "中国"),
    (5, "广东", "华南", "中国"), (6, "广西", "华南", "中国"),
    (7, "福建", "华南", "中国"), (8, "北京", "华北", "中国"),
    (9, "天津", "华北", "中国"), (10, "河北", "华北", "中国"),
    (11, "山东", "华北", "中国"), (12, "四川", "西南", "中国"),
    (13, "重庆", "西南", "中国"), (14, "云南", "西南", "中国"),
    (15, "湖北", "华中", "中国"), (16, "湖南", "华中", "中国"),
    (17, "河南", "华中", "中国"), (18, "辽宁", "东北", "中国"),
    (19, "陕西", "西北", "中国"), (20, "新疆", "西北", "中国"),
]
# 华东/华南权重高，贴近真实订单分布
REGION_WEIGHTS = [18, 14, 14, 6, 16, 4, 5, 10, 4, 5, 7, 7, 4, 3, 6, 5, 6, 3, 4, 2]

CATEGORIES = {
    "数码": (["华为", "小米", "苹果", "联想"], 800, 8000),
    "家电": (["海尔", "美的", "格力", "西门子"], 500, 12000),
    "服饰": (["优衣库", "李宁", "安踏", "耐克"], 80, 1500),
    "食品": (["三只松鼠", "良品铺子", "伊利", "蒙牛"], 20, 400),
    "母婴": (["babycare", "好孩子", "飞鹤", "帮宝适"], 50, 2000),
    "家居": (["宜家", "源氏木语", "林氏家居", "全友"], 200, 6000),
}
MEMBER_LEVELS = ["普通会员", "银卡会员", "金卡会员", "钻石会员"]
STATUSES = ["已支付", "已取消", "已退款"]
STATUS_WEIGHTS = [88, 7, 5]


def esc(s: str) -> str:
    return s.replace("'", "''")


def main() -> None:
    print("USE dw;")
    print("SET FOREIGN_KEY_CHECKS=0;")
    for t in ["fact_order", "dim_region", "dim_customer", "dim_product", "dim_date"]:
        print(f"TRUNCATE TABLE {t};")
    print("SET FOREIGN_KEY_CHECKS=1;")

    print("INSERT INTO dim_region VALUES")
    print(",\n".join(f"({i},'{p}','{r}','{c}')" for i, p, r, c in REGIONS) + ";")

    customers = []
    for cid in range(1, 201):
        gender = random.choice(["男", "女"])
        level = random.choices(MEMBER_LEVELS, weights=[55, 25, 15, 5])[0]
        customers.append((cid, f"客户{cid:03d}", gender, level))
    print("INSERT INTO dim_customer VALUES")
    print(",\n".join(f"({i},'{n}','{g}','{l}')" for i, n, g, l in customers) + ";")

    products = []  # (id, name, category, brand, base_price)
    pid = 1
    for cat, (brands, lo, hi) in CATEGORIES.items():
        for brand in brands:
            for k in range(1, 4):
                price = round(random.uniform(lo, hi), 2)
                products.append((pid, f"{brand}{cat}产品{k}", cat, brand, price))
                pid += 1
    print("INSERT INTO dim_product VALUES")
    print(",\n".join(f"({i},'{esc(n)}','{c}','{esc(b)}')" for i, n, c, b, _ in products) + ";")

    dates = []
    d = date(2024, 1, 1)
    while d <= date(2025, 12, 31):
        dates.append(d)
        d += timedelta(days=1)
    print("INSERT INTO dim_date VALUES")
    print(",\n".join(
        f"({d:%Y%m%d},{d.year},{(d.month - 1) // 3 + 1},{d.month},{d.day})" for d in dates
    ) + ";")

    # 订单：2024-2025 两年，逐年增长 + 双11/618 季节峰值
    rows = []
    oid = 1
    for d in dates:
        base = 32 if d.year == 2024 else 45
        if d.month == 11 and 1 <= d.day <= 12:
            base = int(base * 2.6)
        elif d.month == 6 and 1 <= d.day <= 20:
            base = int(base * 1.8)
        elif d.weekday() >= 5:
            base = int(base * 1.25)
        for _ in range(random.randint(int(base * 0.7), int(base * 1.3))):
            region_id = random.choices([r[0] for r in REGIONS], weights=REGION_WEIGHTS)[0]
            customer_id = random.randint(1, 200)
            product = random.choice(products)
            qty = random.choices([1, 2, 3, 5], weights=[70, 20, 7, 3])[0]
            amount = round(product[4] * qty * random.uniform(0.85, 1.0), 2)
            status = random.choices(STATUSES, weights=STATUS_WEIGHTS)[0]
            rows.append(
                f"({oid},{customer_id},{product[0]},{d:%Y%m%d},{region_id},{qty},{amount},'{status}')"
            )
            oid += 1
    for i in range(0, len(rows), 1000):
        print("INSERT INTO fact_order VALUES")
        print(",\n".join(rows[i:i + 1000]) + ";")
    print(f"-- 共生成订单 {len(rows)} 行")


if __name__ == "__main__":
    main()
