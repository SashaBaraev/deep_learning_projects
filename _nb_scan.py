import json
p = r"C:\Users\Aleks\OneDrive\Desktop\CODING\Sasha\deep_learning_projects\02-CNN_embeddings_masking\L06_RNN_Sequence_Classifier.ipynb"
nb = json.load(open(p, encoding="utf-8"))
for i in (6, 14, 16, 17, 19, 20):
    print("=" * 20, "CELL", i, "=" * 20)
    print("".join(nb["cells"][i]["source"]))
