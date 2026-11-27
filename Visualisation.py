import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("Final_data_2_cleaned.csv")

def clean_label(val):
  if pd.isna(val):
    return np.nan
  parts = []
  for p in str(val).split(","):
    p = p.strip()
    if len(p) > 2 and p[0].isalpha() and p[1] == ")":
      p = p[2:].strip()
    parts.append(p)
  return ", ".join(parts)


df["Age"] = df["Q1. What is your age group?"].apply(clean_label)
df["Gender"] = df["Q2. What is your gender?"].apply(clean_label)
df["Music"] = df["Q11. Which type of music do you prefer?"].apply(clean_label)
df["Dance"] = df["Q8. Which Indian classical dance form do you know?"].apply(
    clean_label
)

def simplify_dance(val):
  if pd.isna(val):
    return np.nan
  s = str(val).strip()
  if s == "I don't know any":
    return "None known"
  items = [
      x.strip() for x in s.split(",") if x.strip() != "I don't know any"
  ]
  return items[0] if len(items) == 1 else "Multiple forms"


df["Dance_Summary"] = df["Dance"].apply(simplify_dance)

age_order = ["Below 18", "18–22", "23–30", "31–40", "Above 40"]
music_order = sorted(df["Music"].dropna().unique())
age_sub = df[df["Age"].isin(["18–22", "23–30", "31–40", "Above 40"])].copy()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))


age_counts = (
    df["Age"].dropna().value_counts().reindex(age_order, fill_value=0)
)
axes[0, 0].bar(
    age_counts.index, age_counts.values, color="#2B5B84", edgecolor="black"
)
axes[0, 0].set_title("Age Distribution (Bar Chart)")
axes[0, 0].set_xlabel("Age Group")
axes[0, 0].set_ylabel("Respondents")


gen_counts = df["Gender"].dropna().value_counts()
axes[0, 1].pie(
    gen_counts.values,
    labels=gen_counts.index,
    autopct="%1.1f%%",
    startangle=140,
)
axes[0, 1].set_title("Gender Distribution (Pie Chart)")


m_sub = age_sub[age_sub["Music"].notna()].copy()
m_sub["Age_Code"] = m_sub["Age"].map({k: i + 1 for i, k in enumerate(age_order)})
data_by_music = [m_sub[m_sub["Music"] == m]["Age_Code"] for m in music_order]
axes[1, 0].hist(
    data_by_music,
    bins=np.arange(0.5, len(age_order) + 1.5, 1),
    label=music_order,
    edgecolor="black",
)
axes[1, 0].set_title("Music Preference by Age Group (Histogram)")
axes[1, 0].set_xlabel("Age Group")
axes[1, 0].set_ylabel("Respondents")
axes[1, 0].set_xticks(range(1, len(age_order) + 1))
axes[1, 0].set_xticklabels(age_order)
axes[1, 0].legend(title="Music Type", fontsize=8)


ct_dance = pd.crosstab(age_sub["Age"], age_sub["Dance_Summary"]).reindex(
    ["18–22", "23–30", "31–40", "Above 40"], fill_value=0
)
key_dance = [
    c
    for c in ["Multiple forms", "None known", "Bharatanatyam", "Kathak"]
    if c in ct_dance.columns
]
ct_dance[key_dance].plot(kind="bar", ax=axes[1, 1], edgecolor="black")
axes[1, 1].set_title("Key Dance Knowledge Categories by Age Group")
axes[1, 1].set_xlabel("Age Group")
axes[1, 1].set_ylabel("Respondents")
axes[1, 1].tick_params(axis="x", rotation=0)
axes[1, 1].legend(title="Dance Form", fontsize=8)

plt.tight_layout()
plt.savefig("four_panel_viz.png", dpi=200, bbox_inches="tight")
plt.show()