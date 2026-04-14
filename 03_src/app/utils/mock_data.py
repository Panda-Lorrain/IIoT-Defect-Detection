"""
模拟工业检测数据生成器
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import streamlit as st

from .config import CLASS_NAMES_EN, DEFECT_CLASSES


@st.cache_data
def generate_mock_data(n_days: int = 30, n_records: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    生成模拟工业检测记录。

    字段:
        id, timestamp, defect_type, defect_type_zh, confidence,
        is_alert, alert_level, status
    """
    np.random.seed(seed)

    end_date = datetime.now().replace(hour=23, minute=59, second=59)
    start_date = end_date - timedelta(days=n_days)

    timestamps = pd.date_range(start=start_date, end=end_date, periods=n_records)

    # 缺陷类型分布 — 大部分正常(约 40%), 其余按类别分配
    defect_probs = [0.40, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]
    defect_indices = np.random.choice(len(defect_probs), size=n_records, p=defect_probs)

    defect_types = []
    defect_types_zh = []
    confidences = []
    is_alert_list = []
    alert_levels = []
    statuses = []

    for idx in defect_indices:
        if idx == 0:
            # 正常 — 无缺陷
            defect_types.append("normal")
            defect_types_zh.append("正常")
            confidences.append(round(np.random.uniform(0.85, 0.99), 4))
            is_alert_list.append(False)
            alert_levels.append("")
            statuses.append("")
        else:
            cls_info = DEFECT_CLASSES[idx - 1]
            defect_types.append(cls_info["en"])
            defect_types_zh.append(cls_info["zh"])
            conf = round(np.random.uniform(0.15, 0.98), 4)
            confidences.append(conf)

            # 告警规则: conf < 0.5 或特定类型
            is_alert = conf < 0.50 or cls_info["en"] in ("crazing", "rolled_in_scale")
            is_alert_list.append(is_alert)

            if is_alert:
                if conf < 0.30 or cls_info["en"] == "crazing":
                    alert_levels.append("紧急")
                elif conf < 0.50:
                    alert_levels.append("严重")
                else:
                    alert_levels.append("一般")

                # 处理状态
                status_choice = np.random.choice(
                    ["待处理", "已确认", "已修复"],
                    p=[0.50, 0.30, 0.20]
                )
                statuses.append(status_choice)
            else:
                alert_levels.append("")
                statuses.append("")

    df = pd.DataFrame({
        "id": range(1, n_records + 1),
        "timestamp": timestamps,
        "defect_type": defect_types,
        "defect_type_zh": defect_types_zh,
        "confidence": confidences,
        "is_alert": is_alert_list,
        "alert_level": alert_levels,
        "status": statuses,
    })

    return df


@st.cache_data
def get_daily_summary(df: pd.DataFrame) -> pd.DataFrame:
    """按天汇总检测数据"""
    df_copy = df.copy()
    df_copy["date"] = df_copy["timestamp"].dt.date
    daily = df_copy.groupby("date").agg(
        total=("id", "count"),
        defects=("is_alert", "sum"),
    ).reset_index()
    daily["defect_rate"] = (daily["defects"] / daily["total"] * 100).round(2)
    return daily


@st.cache_data
def get_defect_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """缺陷类型分布（仅缺陷记录）"""
    defects_df = df[df["defect_type"] != "normal"].copy()
    dist = defects_df.groupby(["defect_type", "defect_type_zh"]).size().reset_index(name="count")
    dist = dist.sort_values("count", ascending=False).reset_index(drop=True)
    return dist
