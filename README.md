# Kernel Methods and Dimensionality Reduction

This repository contains two applied machine learning notebooks focusing on advanced model concepts: kernel methods, radial basis function networks, support vector machines, singular value decomposition, and eigenfaces.

The project is structured as a portfolio-ready machine learning lab that demonstrates both mathematical understanding and practical implementation in Python.

## Project Overview

The repository consists of two main parts:

1. **Kernel Methods and RBF Networks**
   - Implements common kernel functions
   - Builds Lloyd's K-Means algorithm from scratch
   - Trains a Radial Basis Function network for binary classification
   - Compares the custom RBF network with an SVM using an RBF kernel

2. **SVD, Eigenfaces and Dimensionality Reduction**
   - Uses Singular Value Decomposition to extract eigenfaces
   - Reconstructs face images using different ranks
   - Analyzes reconstruction error and explained variance
   - Applies reduced-dimensional face representations to classification

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── kernel_methods_rbf_networks.ipynb
│   └── svd_eigenfaces_dimensionality_reduction.ipynb
└── docs/
    └── project_summary.md
```

## Notebook 1: Kernel Methods and RBF Networks

File:

```text
notebooks/kernel_methods_rbf_networks.ipynb
```

This notebook works with a synthetic non-linear binary classification dataset generated with `make_moons`.

Main components:

- Linear kernel
- Polynomial kernel
- Radial Basis Function kernel
- K-Means clustering implementation
- RBF network classifier
- Model evaluation
- Comparison against an SVM with RBF kernel

The main idea is to show how non-linear decision boundaries can be learned either by explicitly building RBF-based features or by using kernelized models such as SVMs.

## Notebook 2: SVD, Eigenfaces and Dimensionality Reduction

File:

```text
notebooks/svd_eigenfaces_dimensionality_reduction.ipynb
```

This notebook applies Singular Value Decomposition to face images from the Labeled Faces in the Wild dataset.

Main components:

- Mean-centering image data
- Computing SVD
- Extracting eigenfaces
- Reconstructing images with different numbers of components
- Plotting singular values and cumulative explained variance
- Measuring reconstruction error
- Using reduced-dimensional representations for classification

The main idea is to show how high-dimensional image data can be compressed while preserving the most important information for reconstruction and classification.

## Key Concepts

- Kernel methods
- Kernel trick
- Non-linear classification
- RBF kernels
- K-Means clustering
- RBF networks
- Support Vector Machines
- Singular Value Decomposition
- Dimensionality reduction
- Eigenfaces
- Reconstruction error
- Explained variance
- Classification using compressed features

## Technologies Used

- Python
- NumPy
- Matplotlib
- scikit-learn
- Jupyter Notebook

## Installation

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Then open one of the notebooks inside the `notebooks/` folder.

## Requirements

The project uses the following main libraries:

```text
numpy
matplotlib
scikit-learn
jupyter
```

## Example Workflow

```bash
git clone https://github.com/<your-username>/kernel-methods-and-dimensionality-reduction.git
cd kernel-methods-and-dimensionality-reduction

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

## What This Project Demonstrates

This project demonstrates the ability to:

- implement core machine learning methods from scratch
- understand how kernels enable non-linear classification
- use clustering to construct RBF network features
- compare custom implementations with scikit-learn models
- apply SVD to high-dimensional image data
- analyze compression, reconstruction, and classification trade-offs
- present machine learning experiments in a structured and reproducible way

## Notes

The notebooks were originally developed as part of a machine learning lab and have been renamed and organized for a clean GitHub portfolio presentation.
