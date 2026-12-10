# Artificial Intelligence — Learning Path

[![GitHub stars](https://img.shields.io/github/stars/hasan2733/artificial-intelligence?style=social)](https://github.com/hasan2733/artificial-intelligence/stargazers)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**Website:** [hasan2733.github.io/artificial-intelligence](https://hasan2733.github.io/artificial-intelligence/)

A structured learning path for Artificial Intelligence — from Python
fundamentals to Machine Learning, Deep Learning, and Reinforcement Learning.
This repository contains Jupyter notebooks, study notes, research papers,
datasets, and hands-on projects, organised in beginner-to-advanced order.

If you find this repository useful, please consider giving it a ⭐ — it helps
others discover it.

## Learning Path

| Step | Level | Folder | What You Will Learn |
| --- | --- | --- | --- |
| 1 | Beginner | [Notebooks/Basic/](Notebooks/Basic/) | Python, NumPy, Pandas, data visualisation, PyTorch basics, gradient descent |
| 2 | Intermediate | [Notebooks/ML/](Notebooks/ML/) | Regression, classification, clustering, cross-validation, XGBoost, and a breast-cancer prediction project |
| 3 | Intermediate | [Notebooks/DL/](Notebooks/DL/) | Neural networks, CNNs, RNN / LSTM, Transformers |
| 4 | Advanced | [Notebooks/Reinforcement_Learning/](Notebooks/Reinforcement_Learning/) | Reinforcement learning, Q-learning, DQN |
| 5 | Projects | [Notebooks/Implementation/](Notebooks/Implementation/) | Cardiovascular disease prediction with AutoML, and a paper vs corrected pipeline comparison |

## Contents

### 1. Foundations — [Notebooks/Basic/](Notebooks/Basic/)

- `python_basics.ipynb` — Python basics
- `numpy.ipynb` — NumPy
- `pandas.ipynb` — Pandas
- `matplotlib_and_seaborn_data_visualizing.ipynb` — data visualisation with Matplotlib and Seaborn
- `PyTorch_Basics.ipynb` — PyTorch basics
- `gd_VS_sdg_VS_miniBatch.ipynb` — gradient descent vs stochastic GD vs mini-batch GD

### 2. Machine Learning — [Notebooks/ML/](Notebooks/ML/)

- `Linear_Regression.ipynb` — linear regression
- `Ridge_Lasso_Regression.ipynb` — Ridge (L2) and Lasso (L1) regularization
- `Logistic_regression.ipynb` — logistic regression
- `Decision_Trees.ipynb` — decision trees
- `K_Fold_Cross_validation.ipynb` — K-fold cross-validation
- `GridSearchCV.ipynb` — hyperparameter tuning with GridSearchCV
- `K_means_clustering.ipynb` and `K_means_clustering_exercise.ipynb` — K-means clustering
- `DBSCAN_clustering.ipynb` — DBSCAN density-based clustering
- `Random_Forest.ipynb` — random forest
- `AdaBoost.ipynb` — AdaBoost (adaptive boosting)
- `SVM.ipynb` — support vector machines
- `XgbBoost.ipynb` — XGBoost
- `cosine_similarity.ipynb` — cosine similarity
- `knn.ipynb` and `knn_exercise.ipynb` — K-nearest neighbours
- `naive_bayes.ipynb` and `naive_bayes_exercise.ipynb` — naive Bayes
- `outlier_detection_using_IQR.ipynb` — outlier detection with IQR
- `PCA.ipynb` — principal component analysis (dimensionality reduction)
- `Breast_Cancer_Logistic_Regression/` — breast-cancer prediction project (`Breast_Cancer_LR.ipynb`, `data.csv`)

### 3. Deep Learning — [Notebooks/DL/](Notebooks/DL/)

- `ANN/Single_Layer_Perceptron.ipynb` — single-layer perceptron
- `Accuracy/Confusion_matrix.ipynb` — accuracy and confusion matrix
- `CNN/cats_vs_dogs_simple_binary_classification_using_cnn.ipynb` — cats vs dogs image classification with a CNN
- `CNN/data_augmentation.ipynb` — data augmentation
- `CNN/Object_Detection/` — YOLO object detection (`YoLo.ipynb`, `YOLO_Full_Architecture_Notes.md`)
- `CNN/Pre_Trained_model/` — pre-trained models: MobileNetV2 flowers classification, VGG19 cats vs dogs, ImageNet labels
- `RNN/RNN_LSTM.ipynb` — RNN and LSTM
- `Transformer/` — `transformer.ipynb`, `bangla_text_generator.ipynb` (with `stories.txt`), `transformer_architecture.png`

### 4. Reinforcement Learning — [Notebooks/Reinforcement_Learning/](Notebooks/Reinforcement_Learning/)

- `Reinforcement_Learning.ipynb` — reinforcement learning basics
- `Q_Learning.ipynb` — Q-learning
- `DQN.ipynb` — deep Q-network
- [Q-Learning.pdf](Notebooks/Reinforcement_Learning/Q-Learning.pdf) — Q-learning notes (PDF)

### 5. Projects — [Notebooks/Implementation/](Notebooks/Implementation/)

- `CVD_paper_vs_corrected_pipeline.ipynb` — cardiovascular disease: paper pipeline vs corrected pipeline
- `Cardiovascular_disease_Prediction_with_AutoML.ipynb` — cardiovascular disease prediction with AutoML
- `cleveland_dataset.ipynb` — Cleveland heart-disease dataset

## Resources

### Papers — [document/Adv_topics/](document/Adv_topics/)

- [GCN.pdf](document/Adv_topics/GCN.pdf) — Graph Convolutional Networks
- [ViT_compressed.pdf](document/Adv_topics/ViT_compressed.pdf) — Vision Transformer
- [Latent Diffusion.pdf](document/Adv_topics/Latent%20Diffusion.pdf) — latent diffusion models
- [Explainable Ai (XAI)_compressed.pdf](document/Adv_topics/Explainable%20Ai%20%28XAI%29_compressed.pdf) — explainable AI
- [Advanced Topics in Artificial Intelligence_updated_compressed.pdf](document/Adv_topics/Advanced%20Topics%20in%20Artificial%20Intelligence_updated_compressed.pdf) — advanced topics, updated

### Study Notes — [document/My_Notes/](document/My_Notes/)

- `Accuracy_Evaluation_Guide.md` — how to evaluate accuracy
- `transfer_learning.md` — transfer learning
- [back_propagation_m.pdf](document/My_Notes/back_propagation_m.pdf) — backpropagation

### Datasets — [Notebooks/datasets/](Notebooks/datasets/)

- `diabetes.csv`, `homeprices_banglore.csv`, `salaries.csv` — datasets used by the notebooks

### Assignments and Homework

- [document/Assignment/](document/Assignment/) — `AI_assignment_1_simple_simulation.ipynb` and [Advanced Topics in Artificial Intelligence_ V4_compressed.pdf](document/Assignment/Advanced%20Topics%20in%20Artificial%20Intelligence_%20V4_compressed.pdf)
- [document/HW/](document/HW/) — `home_works_ann_single_layer_perceptron.docx`

## How to Use This Repository

1. Select a step from the Learning Path table above.
2. Open the linked folder to view its contents.
3. Open any notebook directly in your browser, or launch it in Google Colab.
4. Datasets required by the notebooks are available in [Notebooks/datasets/](Notebooks/datasets/).

## About the Author

**Abid Hasan** is a final-year student at Southeast University, learning
Artificial Intelligence through hands-on practice. This repository documents
that learning journey — every notebook, note, and project here was built
while studying the subject.

## Connect with Me

- GitHub: [github.com/hasan2733](https://github.com/hasan2733)
- Portfolio: [abidhasan27.me](https://abidhasan27.me)

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
