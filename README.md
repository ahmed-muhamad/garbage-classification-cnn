# Garbage Classification with Convolutional Neural Networks

An image classifier that sorts waste photos into five recyclable categories (cardboard, glass, metal, paper, plastic), with the goal of automating recycling. The team designed and trained its own CNN, then compared it with ResNet50 transfer learning.

| | |
|---|---|
| Course | CSE472 Artificial Intelligence, Ain Shams University |
| Term | Spring 2024 |
| Stack | Python, TensorFlow / Keras, PyTorch (transfer-learning baseline), NumPy, Matplotlib, Jupyter |
| Type | Team project, 5 members |

## Results

| Model | Test accuracy |
|---|---|
| Custom CNN | 97.29% (test loss 0.091) |
| ResNet50 (transfer learning) | Higher accuracy, at much greater model size and computational cost |

The custom CNN reached 99.5% training accuracy and up to 99.6% validation accuracy within 60 epochs. Early stopping (on validation loss, patience 7) prevented overfitting.

## Approach

1. **Data.** The TrashNet dataset by Gary Thung, using the five classes above, with an 80/20 split between training and test data.
2. **Preprocessing and augmentation.** Images are resized and normalised, then augmented with random flips, rotations, shifts and zoom to increase variety.
3. **Model.** Stacked convolution and max-pooling blocks with dropout, then fully connected layers with a softmax output, trained with Adam and categorical cross-entropy (batch size 45).
4. **Baseline.** ResNet50 pre-trained on ImageNet and fine-tuned on the same data, compared with confusion matrices and per-class predictions.

## Run

1. Download the TrashNet dataset ([garythung/trashnet](https://github.com/garythung/trashnet)) and place the class folders in `garythung-dataset/` (`cardboard/`, `glass/`, `metal/`, `paper/`, `plastic/`). The images are not stored in this repository.
2. Install the dependencies and open the notebook:
   ```sh
   pip install tensorflow numpy pandas matplotlib jupyter
   jupyter notebook jpnotebook.ipynb
   ```

## Repository structure

```
jpnotebook.ipynb      data loading, augmentation, CNN definition, training and evaluation
main.py               shared imports
docs/                 project report and proposal
```

## Documentation

- [Project report](docs/project-report.pdf): dataset, preprocessing, architecture, training curves, evaluation and the ResNet50 comparison
- [Project proposal](docs/project-proposal.pdf)

## Team

Ahmed Ehab El-Baramony, Ahmed Mohamed Mostafa, Hesham El-Afandi, Omar Tamer, Ahmed El-Henawy.
