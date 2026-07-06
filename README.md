# Intelligent Form Extraction with LayoutLM

Fine-tuned LayoutLM model for structured information extraction from scanned forms using the FUNSD dataset.

## Overview

This project fine-tunes Microsoft's LayoutLM (v1) for token-level document understanding on the FUNSD dataset — 199 fully annotated form images with headers, questions, and answers. The notebook pipeline loads and preprocesses form images with OCR text and bounding boxes, fine-tunes `TFLayoutLMForTokenClassification` via Hugging Face Transformers and Keras, evaluates with seqeval, and runs inference with bounding-box visualization.

This is a foundational document AI workflow common in forward-deployed engineering: taking unstructured form images and extracting labeled fields for downstream business processes.

## Tech Stack

- Python 3.9+
- TensorFlow 2.10+
- Hugging Face Transformers (`TFLayoutLMForTokenClassification`)
- Hugging Face Datasets (FUNSD)
- seqeval, TensorBoard
- pytesseract, Pillow (OCR and image processing)

## Features

- FUNSD dataset loading and preprocessing (149 train / 50 test examples)
- LayoutLM fine-tuning with token classification labels
- Training with TensorBoard logging and PushToHub callback
- seqeval metric evaluation during training
- Inference pipeline with bounding-box visualization on form images

## Getting Started

### Prerequisites

- Python 3.9
- Jupyter Notebook or Google Colab
- GPU recommended for training

### Installation

Dependencies are installed within the notebook:

```bash
pip install pytesseract transformers datasets seqeval tensorboard tensorflow pillow
```

### Run

Open and execute:

```
Fine_Tuning_LayoutLM_Model_on_FUNSD_Dataset_for_document_extraction.ipynb
```

## Dataset / Results

- **Dataset:** FUNSD (Form Understanding in Noisy Scanned Documents) via Hugging Face `datasets`
- **Base model:** `microsoft/layoutlm-base-uncased`
- **Reported F1:** ~0.75 overall after fine-tuning (as documented in notebook)

## Project Structure

```
Fine_Tuning_LayoutLM_Model_on_FUNSD_Dataset_for_document_extraction.ipynb
```

## Use Case

Enterprise document processing pipelines where scanned forms must be parsed into structured fields — insurance claims, onboarding paperwork, compliance forms — using layout-aware transformers rather than plain OCR.
