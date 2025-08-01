import streamlit as st
import os
from pdf_processor import PDFProcessor
from qa_model import QAModel

# Initialize session state
if 'pdf_text' not in st.session_state:
    st.session_state.pdf_text = ""
if 'pdf_chunks' not in st.session_state:
    st.session_state.pdf_chunks = []
if 'qa_model' not in st.session_state:
    st.session_state.qa_model = None
if 'pdf_uploaded' not in st.session_state:
    st.session_state.pdf_uploaded = False

# Page configuration
st.set_page_config(
    page_title="PDF Question Answering System",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Question Answering System")
st.markdown("Upload a PDF document and ask questions about its content using AI!")

# Initialize processors
@st.cache_resource
def load_qa_model():
    """Load the QA model and cache it"""
    return QAModel()

@st.cache_resource
def load_pdf_processor():
    """Load the PDF processor and cache it"""
    return PDFProcessor()

# Load models
try:
    pdf_processor = load_pdf_processor()
    qa_model = load_qa_model()
    st.session_state.qa_model = qa_model
except Exception as e:
    st.error(f"Error loading models: {str(e)}")
    st.stop()

# Sidebar for PDF upload
with st.sidebar:
    st.header("📁 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        help="Upload a PDF document to analyze"
    )
    
    if uploaded_file is not None:
        if not st.session_state.pdf_uploaded or st.session_state.get('current_file') != uploaded_file.name:
            with st.spinner("Processing PDF..."):
                try:
                    # Extract text from PDF
                    pdf_text = pdf_processor.extract_text(uploaded_file)
                    
                    if not pdf_text.strip():
                        st.error("No text could be extracted from this PDF. Please ensure the PDF contains readable text.")
                    else:
                        # Chunk the text for better processing
                        chunks = pdf_processor.chunk_text(pdf_text)
                        
                        # Store in session state
                        st.session_state.pdf_text = pdf_text
                        st.session_state.pdf_chunks = chunks
                        st.session_state.pdf_uploaded = True
                        st.session_state.current_file = uploaded_file.name
                        
                        st.success(f"✅ PDF processed successfully!")
                        st.info(f"📊 Document contains {len(pdf_text)} characters in {len(chunks)} chunks")
                        
                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")
                    st.session_state.pdf_uploaded = False
    
    # Display current document info
    if st.session_state.pdf_uploaded:
        st.success(f"Current document: {st.session_state.get('current_file', 'Unknown')}")
        if st.button("Clear Document"):
            st.session_state.pdf_text = ""
            st.session_state.pdf_chunks = []
            st.session_state.pdf_uploaded = False
            st.session_state.current_file = ""
            st.rerun()

# Main content area
if st.session_state.pdf_uploaded:
    st.header("🤖 Ask Questions")
    
    # Question input
    question = st.text_area(
        "Enter your question about the PDF:",
        height=100,
        placeholder="e.g., What is the main topic of this document?",
        help="Ask any question about the content of your uploaded PDF"
    )
    
    # Answer generation
    if st.button("Get Answer", type="primary", use_container_width=True):
        if question.strip():
            with st.spinner("Generating answer..."):
                try:
                    # Get answer from the QA model
                    answer = qa_model.answer_question(question, st.session_state.pdf_chunks)
                    
                    if answer:
                        st.header("💡 Answer")
                        st.write(answer['answer'])
                        
                        # Show confidence score if available
                        if 'confidence' in answer:
                            confidence = answer['confidence']
                            
                            # Color code confidence levels
                            if confidence >= 0.5:
                                confidence_color = "🟢"
                                confidence_text = "High confidence"
                            elif confidence >= 0.25:
                                confidence_color = "🟡"
                                confidence_text = "Medium confidence"
                            else:
                                confidence_color = "🔴"
                                confidence_text = "Low confidence - answer may not be relevant"
                            
                            st.progress(confidence)
                            st.caption(f"{confidence_color} {confidence_text}: {confidence:.2%}")
                            
                            # Show warning for low confidence answers
                            if confidence < 0.25:
                                st.warning("⚠️ This answer has low confidence. The question may not be related to the document content.")
                        
                        # Show source context if available
                        if 'context' in answer and answer['context']:
                            with st.expander("📖 Source Context"):
                                st.write(answer['context'])
                    else:
                        st.warning("Could not generate an answer. Please try rephrasing your question.")
                        
                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")
        else:
            st.warning("Please enter a question.")
    
    # Display document preview
    with st.expander("📄 Document Preview"):
        preview_text = st.session_state.pdf_text[:2000]
        if len(st.session_state.pdf_text) > 2000:
            preview_text += "\n\n... (truncated)"
        st.text_area("Document Content", preview_text, height=300, disabled=True)

else:
    # Welcome message
    st.info("👆 Please upload a PDF file using the sidebar to get started!")
    
    # Instructions
    st.header("📋 How to Use")
    st.markdown("""
    1. **Upload a PDF**: Use the file uploader in the sidebar to select your PDF document
    2. **Wait for Processing**: The system will extract and process the text from your PDF
    3. **Ask Questions**: Enter your question in the text area below
    4. **Get Answers**: Click 'Get Answer' to receive AI-generated responses based on your document
    
    ### 💡 Tips for Better Results
    - Ask specific questions about the document content
    - Use clear, well-formed questions related to what's in your PDF
    - The system will tell you if your question isn't related to the document
    - If you get a low confidence answer, try asking more specific questions
    - Ensure your PDF contains readable text (not just images)
    """)
    
    st.header("🔧 Technical Details")
    st.markdown("""
    - **PDF Processing**: Extracts text using PyPDF2
    - **AI Model**: Uses DistilBERT for question answering
    - **Text Chunking**: Splits large documents for optimal processing
    - **Local Processing**: All processing happens locally for privacy
    """)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit and Hugging Face Transformers 🤗")
