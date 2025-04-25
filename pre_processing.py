import sentencepiece as spm

def text_process():
    # todo:
    # 将数据集文本整合为一个txt文件，再使用sentencepiece进行分词
    pass

if __name__=="__main__":
    model_name = "./tokenizer/test"
    model_type = "unigram"
    vocab_size = 2000


    spm.SentencePieceTrainer.Train(input='test.txt', vocab_size=vocab_size, model_type=model_type, model_prefix=model_name,
                                character_coverage=0.9995)