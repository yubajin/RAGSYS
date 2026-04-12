
# -*- coding: utf-8 -*-

import re
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_community.text_splitter import RecursiveCharacterTextSplitter


def split_sentence_comm(text):
    sent = re.split(r'(。|？|！|\...\...)', text)

    # print(sent)

    chunks = []

    for sen, pun in zip(sent[::2], sent[1::2]):
        chunks.append(sen + pun)
    print(chunks)

# 固定词语分割
def split_sentence_fixed(text):
    chunks = []
    for i in range(0, len(text), 50):
        # print(text[i:i+50])fixed
        chunks.append(text[i:i + 50])
    print(chunks)

# 重叠分割
def overlap_split(text, n, stride):
    for i in  range(0, len(text), stride):
        print(text[i: i + n])


# 递归分割
def split_sentence_recursive(text):
    spid_data = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=10,
        length_function=len,
    )
    print(spid_data)
    data = spid_data.split_text(text)
    print(data)
# aa = [1,2,3,4,5]
# bb = [6,7,8,9,10]
# for i in zip(aa, bb):
#     print(i)

if __name__ == '__main__':
    text = "自然语言处理（NLP），作为计算机科学、人工智能与语言学的交融之地，致力于赋予计算机解析和处理人类语言的能力。在这个领域，机器学习发挥着至关重要的作用。利用多样的算法，机器得以分析、领会乃至创造我们所理解的语言。从机器翻译到情感分析，从自动摘要到实体识别，NLP的应用已遍布各个领域。随着深度学习技术的飞速进步，NLP的精确度与效能均实现了巨大飞跃。如今，部分尖端的NLP系统甚至能够处理复杂的语言理解任务，如问答系统、语音识别和对话系统等。NLP的研究推进不仅优化了人机交流，也对提升机器的自主性和智能水平起到了关键作用。"

    # split_sentence_comm(text)
    # split_sentence_fixed(text)
    # overlap_split(text, 100, 20)
    split_sentence_recursive(text)




