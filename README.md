# Introduction
GeoPPIS is a deep learning model for predicting protein-protein interaction (PPI) sites. It uses a geometric graph learning module to capture 3D protein structures, outperforming traditional methods. With transfer learning and post-prediction strategies, GeoPPIS achieves robust, state-of-the-art performance, aiding precision medicine and drug development.
# System requirement
```
pip install -r requirements.txt
```  

# Run GeoPPIS for prediction
# Run GeoPPIS for Training and Prediction
To train the model or predict binding sites using the sequence in `./datasets/Test_60.fa`, run the following command:
```
python ./main.py
```
# Process Data and Train GeoPPIS

To process your own data and complete the entire GeoPPIS workflow (feature extraction, processing, and training):

**1.** Download the pre-trained ProtT5-XL-UniRef50 model in [here](https://github.com/agemagician/ProtTrans). The downloaded model is stored in `./pretrained_model/Rostlab/prot_t5_xl_uniref50`.  Extracting language model features and normalize them based on the training set：
```
python ./ProtTrans.py --fasta ./datasets/Test_60.fa --out_path ./feature/rawembedd --gpu 0
python ./process_ProtTrans.py
```
**2.** Add permission to execute for [DSSP](https://github.com/cmbi/dssp)  and extract dssp:
```
chmod +x ./Software/dssp-2.0.4/mkdssp
python ./get_dssp.py 
```
**3.** Merge features:
```
python ./pad_feature.py 
```
**4.** Convert format:
```
python ./fa-csv.py
python ./csv-json.py
```
**4.** Start training:
```
python ./main.py
```

# Datasets and models
The datasets used in this study are stored in `./datasets/`  
The trained DeepProSite models can be found in `./gvp/models/`
