

import pandas as pd

fasta_file = "datasets/qingdaoyiyuan_case/case.fa"
ID_list, seq_list, labels = [], [], []

with open(fasta_file, "r") as f:
    lines = f.readlines()
current_id = None
current_seq = []
current_label = []

for line in lines:
    if line[0] == ">":
        if current_id is not None:
            # Save the previous sequence and label
            seq_list.append("".join(current_seq).replace(" ", ""))
            labels.append(current_label)
            ID_list.append(current_id)
        # Start a new sequence
        current_id = line[1:-1].split()[0]  # ID is the first word after ">"
        current_seq = []
        current_label = []
    elif 'A' <= line[0] <= 'Z':
        current_seq.append(line.strip())
    else:
        for i in line.strip('\n'):
            current_label.append(int(i))



# Save the last sequence and label
if current_id is not None:
    ID_list.append(current_id)
    seq_list.append("".join(current_seq).replace(" ", ""))
    # labels.append(",".join(current_label))  # Join label parts into a single string
    labels.append(current_label)  # Join label parts into a single string
    print(len(ID_list))
    print(len(seq_list))
    print(len(labels))


train_dic = {"ID": ID_list, "sequence": seq_list}
train_dataframe = pd.DataFrame(train_dic)
train_dataframe.to_csv('datasets/qingdaoyiyuan_case/case.csv', index=False)

