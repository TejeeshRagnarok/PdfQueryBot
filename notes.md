# Overview

This is a PDF Question Answering System built with Streamlit that allows users to upload PDF documents and ask questions about their content. The application features intelligent fallback modes: it attempts to use Hugging Face transformers with DistilBERT for AI-powered question answering, but gracefully falls back to an enhanced keyword-based search system when AI components are unavailable. The system includes sophisticated relevance checking to ensure answers are truly related to the document content, preventing irrelevant responses when questions don't match the PDF's topic.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit web application framework for rapid prototyping and deployment
- **Session Management**: Utilizes Streamlit's session state to maintain PDF content, processed chunks, and model instances across user interactions
- **Caching Strategy**: Implements `@st.cache_resource` decorators for model loading to prevent reinitialization on every interaction
- **UI Design**: Wide layout configuration with sidebar for file upload and main area for question-answer interface

## Backend Architecture
- **Modular Design**: Three-tier architecture with separate modules:
  - `app.py`: Main application controller and UI logic
  - `pdf_processor.py`: PDF text extraction and chunking logic
  - `qa_model.py`: AI model management and question answering logic
- **Processing Pipeline**: Sequential workflow from PDF upload → text extraction → chunking → question answering
- **Error Handling**: Comprehensive exception handling with user-friendly error messages

## Text Processing Strategy
- **PDF Extraction**: Uses PyPDF2 library for reliable PDF text extraction across multiple pages
- **Text Chunking**: Implements overlapping text chunks (1000 characters with 200 character overlap) to maintain context while staying within model token limits
- **Text Cleaning**: Built-in text preprocessing to handle PDF extraction artifacts

## AI/ML Architecture
- **Model Selection**: Uses DistilBERT-base-cased model fine-tuned on SQuAD dataset for efficient question answering
- **Pipeline Approach**: Leverages Hugging Face transformers pipeline for simplified inference
- **Context Management**: Handles maximum context length limitations (512 tokens) through intelligent text chunking
- **CPU Optimization**: Configured for CPU inference to maintain compatibility across different deployment environments

# External Dependencies

## Core Libraries
- **Streamlit**: Web application framework for the user interface
- **PyPDF2**: PDF text extraction library for document processing
- **Transformers**: Hugging Face library providing pre-trained NLP models
- **PyTorch**: Deep learning framework required by transformers

## AI Models
- **DistilBERT-base-cased-distilled-squad**: Pre-trained question answering model from Hugging Face Hub
- **AutoTokenizer**: Automatic tokenizer loading for the chosen model
- **AutoModelForQuestionAnswering**: Pre-trained model architecture for question answering tasks

## System Dependencies
- **Python Standard Library**: io, re, logging modules for file handling and text processing
- **Typing**: Type hints for better code documentation and IDE support