import os
import random
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


# ============================== 路径配置 ===================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RATINGS_PATH = os.path.join(BASE_DIR, "processed_ratings.csv")
JOKES_PATH = os.path.join(BASE_DIR, "Dataset4JokeSet.xlsx")


# ====================== 推荐核心逻辑（实验七提取 + 改造）=====================

def load_data(ratings_path: str, jokes_path: str):
    """
    读取评分数据与笑话文本。
    评分数据：长格式 user_id / joke_id / rating
    笑话文本：无表头的单列
    """
    ratings = pd.read_csv(ratings_path)
    jokes = pd.read_excel(jokes_path, header=None)
    joke_texts = jokes[0].tolist()
    return ratings, joke_texts


def build_svd_similarity_matrix(ratings: pd.DataFrame, n_components: int = 20,
                                 random_state: int = 42):
    """
    构造 SVD 后的笑话相似度矩阵（实验七方法三的核心逻辑）。

    步骤：
      1) pivot 成 笑话×用户 的矩阵，缺失填 0
      2) TruncatedSVD 降到 n_components 维潜在空间（实验七用 20）
      3) 在潜在空间用 cosine_similarity 算 笑话×笑话 相似度
    """
    rating_matrix = ratings.pivot_table(
        index="joke_id", columns="user_id", values="rating", fill_value=0
    )
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_reduced = svd.fit_transform(rating_matrix.values)
    sim = cosine_similarity(X_reduced, X_reduced)
    joke_ids = rating_matrix.index.tolist()
    joke_id_to_idx = {j: i for i, j in enumerate(joke_ids)}
    return sim, joke_ids, joke_id_to_idx


def get_rated_jokes(ratings: pd.DataFrame, min_count: int = 1):
    """返回有用户评分的笑话 ID 列表（用于跳过无评分的 22 个笑话）"""
    counts = ratings.groupby("joke_id")["rating"].count()
    return counts[counts >= min_count].index.tolist()


def recommend_for_user(
    user_ratings: dict,
    similarity_matrix: np.ndarray,
    joke_ids: list,
    joke_id_to_idx: dict,
    rated_joke_ids: list,
    top_k: int = 5,
):
    """
    【实验八改造后的推荐函数】

    与实验七的差异：
      - 实验七：给定 1 个 joke_id，返回与其最相似的 Top-K 笑话
      - 实验八：给定用户对 3 个笑话的评分，返回综合 Top-5 推荐

    改造思路：
      1) 每个被评过分的笑话都对应相似度矩阵中的一行向量
      2) 把这些相似度向量按用户评分做加权求和，得到综合分数向量
      3) 排除掉：①用户已经评过分的笑话；②数据集中没有评分数据的笑话
      4) 从剩余中取分数最高 Top-K
    """
    n = similarity_matrix.shape[0]
    score = np.zeros(n)
    for jid, r in user_ratings.items():
        if jid not in joke_id_to_idx:
            continue
        idx = joke_id_to_idx[jid]
        score += float(r) * similarity_matrix[idx]

    rated_set = set(user_ratings.keys())
    eligible = [j for j in rated_joke_ids if j not in rated_set]
    eligible_idx = [joke_id_to_idx[j] for j in eligible if j in joke_id_to_idx]

    sub_scores = score[eligible_idx]
    order = np.argsort(sub_scores)[::-1][:top_k]
    top_jokes = [eligible[i] for i in order]
    top_scores = sub_scores[order]
    return list(zip(top_jokes, top_scores))


# ============================ Streamlit 应用 ===============================

st.set_page_config(
    page_title="Jester 笑话推荐系统",
    page_icon="😄",
    layout="wide",
)


# 资源加载：用 @st.cache_resource 装饰，整个会话只构建一次
@st.cache_resource(show_spinner="正在加载数据并构建 SVD 相似度矩阵……")
def load_resources():
    """加载数据 + 构建 SVD 相似度矩阵。@st.cache_resource 避免每次交互都重新计算。"""
    ratings, joke_texts = load_data(RATINGS_PATH, JOKES_PATH)
    sim, joke_ids, joke_id_to_idx = build_svd_similarity_matrix(
        ratings, n_components=20, random_state=42
    )
    rated_joke_ids = get_rated_jokes(ratings, min_count=1)
    return ratings, joke_texts, sim, joke_ids, joke_id_to_idx, rated_joke_ids


ratings, joke_texts, sim, joke_ids, joke_id_to_idx, rated_joke_ids = load_resources()

# 评分范围（连续值）：与数据集中保持一致
RATING_MIN, RATING_MAX = float(ratings["rating"].min()), float(ratings["rating"].max())
TOP_K_REC = 5
RANDOM_PICK = 3


# ============================== 侧边栏 ====================================
with st.sidebar:
    st.title("😄 Jester 笑话推荐")
    st.markdown("---")
    st.subheader("📖 关于本应用")
    st.markdown(
        """
        本应用基于 **Jester 笑话评分数据集** 和 **SVD 协同过滤** 算法，
        为用户个性化推荐笑话。

        **使用方法**：
        1. 在主页面给 3 个随机笑话评分
        2. 点击「🎯 获取推荐」按钮
        3. 对推荐的 5 个笑话进行评价
        4. 查看满意度
        """
    )
    st.markdown("---")
    st.subheader("📊 数据集信息")
    st.metric("用户数", f"{ratings['user_id'].nunique():,}")
    st.metric("评分数量", f"{len(ratings):,}")
    st.metric("有评分的笑话数", f"{len(rated_joke_ids)}")
    st.metric("评分范围", f"[{RATING_MIN:.2f}, {RATING_MAX:.2f}]")
    st.markdown("---")
    if st.button("🔄 重新开始", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ============================== 主页面 ====================================
st.title("🎭 笑话推荐系统")
st.caption("基于 SVD 潜在因子模型的协同过滤推荐")
st.markdown("---")


# 初始化 session_state
if "stage" not in st.session_state:
    st.session_state.stage = "rate"  # rate → recommend → rate_rec → done
if "sample_jokes" not in st.session_state:
    # 从有评分的笑话中随机抽 3 个（跳过 22 个无评分的）
    st.session_state.sample_jokes = random.sample(rated_joke_ids, RANDOM_PICK)
if "user_ratings" not in st.session_state:
    st.session_state.user_ratings = {}
if "recommendations" not in st.session_state:
    st.session_state.recommendations = []
if "rec_ratings" not in st.session_state:
    st.session_state.rec_ratings = {}


# ---------- 阶段 1：随机笑话评分 ----------
if st.session_state.stage == "rate":
    st.subheader("第 1 步：给随机笑话评分")
    st.info(
        f"👇 请阅读下面 {RANDOM_PICK} 个笑话，并用滑块打分"
        f"（{RATING_MIN:.0f} ~ {RATING_MAX:.0f}，分越高表示越喜欢）"
    )

    cols = st.columns(RANDOM_PICK)
    for i, jid in enumerate(st.session_state.sample_jokes):
        with cols[i]:
            with st.container(border=True):
                st.markdown(f"**笑话 #{jid}**")
                st.caption(f"评分人数：{int((ratings['joke_id']==jid).sum())}")
                text = joke_texts[jid] if jid < len(joke_texts) else "（文本缺失）"
                st.write(text[:280] + ("…" if len(text) > 280 else ""))
                st.session_state.user_ratings[jid] = st.slider(
                    f"你的评分",
                    min_value=RATING_MIN,
                    max_value=RATING_MAX,
                    value=0.0,
                    step=0.5,
                    key=f"slider_{jid}",
                )

    st.markdown("---")
    if st.button("🎯 获取推荐", type="primary", use_container_width=True):
        st.session_state.stage = "recommend"
        st.rerun()


# ---------- 阶段 2：展示推荐 ----------
elif st.session_state.stage == "recommend":
    st.subheader("第 2 步：为你推荐的 Top-5 笑话")
    with st.spinner("正在生成个性化推荐……"):
        recs = recommend_for_user(
            user_ratings=st.session_state.user_ratings,
            similarity_matrix=sim,
            joke_ids=joke_ids,
            joke_id_to_idx=joke_id_to_idx,
            rated_joke_ids=rated_joke_ids,
            top_k=TOP_K_REC,
        )
        st.session_state.recommendations = recs

    st.success(f"✅ 根据你对 3 个笑话的评分，推荐了 {len(recs)} 个笑话")

    for rank, (jid, score) in enumerate(recs, 1):
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            with c1:
                st.markdown(f"### 🏆 Top {rank}：笑话 #{jid}")
                text = joke_texts[jid] if jid < len(joke_texts) else "（文本缺失）"
                st.write(text)
            with c2:
                st.metric("综合相似度", f"{score:.3f}")
                st.caption(f"被评 {int((ratings['joke_id']==jid).sum())} 次")

    st.markdown("---")
    if st.button("📝 评价这些推荐", type="primary", use_container_width=True):
        st.session_state.stage = "rate_rec"
        st.rerun()


# ---------- 阶段 3：推荐评分 + 满意度 ----------
elif st.session_state.stage == "rate_rec":
    st.subheader("第 3 步：评价推荐结果")
    st.info(f"👇 请对每个推荐的笑话打分（{RATING_MIN:.0f} ~ {RATING_MAX:.0f}）")

    cols = st.columns(2)
    for i, (jid, score) in enumerate(st.session_state.recommendations):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**笑话 #{jid}**（综合相似度 {score:.3f}）")
                text = joke_texts[jid] if jid < len(joke_texts) else "（文本缺失）"
                st.write(text[:240] + ("…" if len(text) > 240 else ""))
                st.session_state.rec_ratings[jid] = st.slider(
                    "你的评分",
                    min_value=RATING_MIN,
                    max_value=RATING_MAX,
                    value=0.0,
                    step=0.5,
                    key=f"rec_slider_{jid}",
                )

    st.markdown("---")
    if st.button("📊 计算满意度", type="primary", use_container_width=True):
        st.session_state.stage = "done"
        st.rerun()


# ---------- 阶段 4：满意度结果 ----------
elif st.session_state.stage == "done":
    st.subheader("第 4 步：推荐满意度")

    ratings_list = list(st.session_state.rec_ratings.values())
    if ratings_list:
        # 满意度 = (r - RATING_MIN) / (RATING_MAX - RATING_MIN) 归一化到 0-100%
        normalized = [(r - RATING_MIN) / (RATING_MAX - RATING_MIN) for r in ratings_list]
        avg_norm = float(np.mean(normalized)) * 100
        avg_raw = float(np.mean(ratings_list))

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("平均原始评分", f"{avg_raw:.2f}")
        with col2:
            st.metric("满意度（0-100%）", f"{avg_norm:.1f}%")
        with col3:
            if avg_norm >= 70:
                emoji = "🤩"
            elif avg_norm >= 40:
                emoji = "🙂"
            else:
                emoji = "😕"
            st.metric("综合评价", emoji)

        st.progress(min(avg_norm / 100, 1.0))

        st.markdown("### 推荐详细评分")
        rows = []
        for (jid, score), r in zip(st.session_state.recommendations,
                                   st.session_state.rec_ratings.values()):
            norm = (r - RATING_MIN) / (RATING_MAX - RATING_MIN) * 100
            rows.append({
                "笑话 ID": jid,
                "综合相似度": round(float(score), 3),
                "原始评分": round(float(r), 2),
                "归一化(%)": f"{norm:.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    if st.button("🔁 再来一次", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ============================== 页脚 ====================================
st.markdown("---")
st.caption(
    "📚 实验八：使用 Streamlit 应用部署 | "
    "推荐方法：SVD 协同过滤 | 数据集：Jester | 作者：陈雅诗 2430130343"
)
