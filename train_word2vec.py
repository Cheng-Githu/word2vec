import jieba
from gensim.models import Word2Vec
import os
import numpy as np
import string

# ==========================
# 全局配置：过滤标点 + 无用词
# ==========================
punctuation = set("。，、；：？！“”‘’（）【】《》…—,.!<>-~@#￥%&*()_+=[]{}：""''")
punctuation.update(string.punctuation)



# ==========================
# 干净分词函数（核心！）
# ==========================
def clean_cut(text):
    words = jieba.lcut(text.strip())
    return [
        w for w in words
        if w.strip()
           and w not in punctuation
           and len(w) >= 2
    ]


# ==========================
# 1. 初始训练
# ==========================
print("=" * 60)
print("开始初始训练...")
with open("data/corpus.txt", "r", encoding="utf-8") as f:
    sentences = f.readlines()

corpus = [clean_cut(s) for s in sentences if s.strip()]

model = Word2Vec(
    sentences=corpus,
    vector_size=128,
    window=5,
    min_count=1,
    workers=4,
    epochs=15
)

if not os.path.exists("model"):
    os.mkdir("model")
model.save("model/word2vec.model")
print("✅ 初始模型训练完成！")

# ==========================
# 2. 寻找【不合群词】
# ==========================
print("\n" + "=" * 60)
print("🔍 最不合群、最孤立的词（分数越低越孤立）")


def get_unsocial_words(wv, topn=30):
    score_dict = {}
    for word in wv.index_to_key:
        sim_list = wv.most_similar(word, topn=10)
        avg_score = np.mean([s for _, s in sim_list])
        score_dict[word] = avg_score
    return sorted(score_dict.items(), key=lambda x: x[1])[:topn]


unsocial_words = get_unsocial_words(model.wv)
for idx, (word, score) in enumerate(unsocial_words):
    print(f"{idx + 1:2d}. {word:10s} | 平均相似度：{score:.4f}")

# ==========================
# 3. 查看【语义对应关系】
# ==========================
print("\n" + "=" * 60)
print("📌 词语语义对应关系（无标点干扰）")

test_words = ["春天", "夏天", "山林", "小镇", "夜晚", "丰收"]
for word in test_words:
    if word in model.wv:
        print(f"\n【{word}】 的相似词：")
        for sim_word, score in model.wv.most_similar(word, topn=5):
            print(f"   → {sim_word} ({score:.2f})")

# ==========================
# 4. 增量训练（添加新样本继续训练）
# ==========================
print("\n" + "=" * 60)
print("⚡ 开始增量训练...")


def incremental_train():
    # 加载旧模型
    model = Word2Vec.load("model/word2vec.model")

    # 读取新文本
    with open("data/new_corpus.txt", "r", encoding="utf-8") as f:
        new_sens = f.readlines()

    # 分词 + 清洗
    new_corpus = [clean_cut(s) for s in new_sens if s.strip()]

    # 增量训练核心
    model.build_vocab(new_corpus, update=True)
    model.train(new_corpus, total_examples=len(new_corpus), epochs=10)

    model.save("model/word2vec_incremental.model")
    print("✅ 增量训练完成！新模型已保存")


incremental_train()

print("\n" + "=" * 60)
print("🎉 全部任务完成！")
print("✅ 初始训练  ✅ 过滤标点  ✅ 不合群词  ✅ 对应关系  ✅ 增量训练")