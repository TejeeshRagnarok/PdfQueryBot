try:
    import torch
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not available. Using basic text search instead.")

from typing import List, Dict, Optional
import re
import logging

class QAModel:
    """Handles question answering using Hugging Face transformers"""
    
    def __init__(self, model_name: str = "distilbert-base-cased-distilled-squad"):
        """
        Initialize QA model
        
        Args:
            model_name: Name of the Hugging Face model to use
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.qa_pipeline = None
        self.max_context_length = 512  # Maximum context length for the model
        self.use_ai = TRANSFORMERS_AVAILABLE
        
        if self.use_ai:
            try:
                self._load_model()
            except Exception as e:
                print(f"Failed to load AI model: {e}")
                print("Falling back to basic text search mode.")
                self.use_ai = False
        else:
            print("Using basic text search mode.")
    
    def _load_model(self):
        """Load the QA model and tokenizer"""
        if not TRANSFORMERS_AVAILABLE:
            raise Exception("Transformers library is not available")
            
        try:
            print(f"Loading QA model: {self.model_name}")
            
            # Load tokenizer and model
            from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
            
            # Create QA pipeline for easier inference
            self.qa_pipeline = pipeline(
                "question-answering",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1  # Use CPU
            )
            
            print("QA model loaded successfully!")
            
        except Exception as e:
            raise Exception(f"Failed to load QA model: {str(e)}")
    
    def answer_question(self, question: str, text_chunks: List[str]) -> Optional[Dict]:
        """
        Answer a question based on the provided text chunks
        
        Args:
            question: Question to answer
            text_chunks: List of text chunks to search for answers
            
        Returns:
            Dictionary with answer, confidence, and context
        """
        if not question or not text_chunks:
            return None
        
        if self.use_ai and self.qa_pipeline:
            return self._ai_answer_question(question, text_chunks)
        else:
            return self._basic_answer_question(question, text_chunks)
    
    def _ai_answer_question(self, question: str, text_chunks: List[str]) -> Optional[Dict]:
        """AI-powered question answering using transformers"""
        best_answer = None
        best_confidence = 0.0
        best_context = ""
        
        try:
            # Search through all chunks to find the best answer
            for chunk in text_chunks:
                if not chunk.strip():
                    continue
                
                # Truncate chunk if it's too long
                chunk = self._truncate_context(chunk)
                
                # Get answer from this chunk
                try:
                    result = self.qa_pipeline({
                        'question': question,
                        'context': chunk
                    })
                    
                    confidence = result['score']
                    
                    # Keep track of the best answer
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_answer = result['answer']
                        best_context = chunk
                        
                except Exception as chunk_error:
                    # Skip this chunk if there's an error
                    continue
            
            if best_answer:
                return {
                    'answer': best_answer,
                    'confidence': best_confidence,
                    'context': best_context
                }
            else:
                return None
                
        except Exception as e:
            raise Exception(f"Error during AI question answering: {str(e)}")
    
    def _basic_answer_question(self, question: str, text_chunks: List[str]) -> Optional[Dict]:
        """Basic question answering using keyword matching and context search"""
        try:
            # Extract keywords from the question
            question_keywords = self._extract_keywords(question.lower())
            
            if not question_keywords:
                return None
            
            best_match = None
            best_score = 0
            best_context = ""
            min_threshold = 2  # Minimum score needed to consider an answer relevant
            
            for chunk in text_chunks:
                if not chunk.strip():
                    continue
                
                chunk_lower = chunk.lower()
                score = 0
                matched_keywords = 0
                
                # Count keyword matches and track how many keywords are found
                for keyword in question_keywords:
                    if keyword in chunk_lower:
                        keyword_count = chunk_lower.count(keyword)
                        score += keyword_count
                        matched_keywords += 1
                
                # Boost score if multiple keywords appear close together
                if len(question_keywords) > 1 and matched_keywords > 1:
                    for i, keyword1 in enumerate(question_keywords):
                        for keyword2 in question_keywords[i+1:]:
                            if keyword1 in chunk_lower and keyword2 in chunk_lower:
                                pos1 = chunk_lower.find(keyword1)
                                pos2 = chunk_lower.find(keyword2)
                                distance = abs(pos1 - pos2)
                                if distance < 200:  # Words are close together
                                    score += 5 - (distance // 40)  # Closer = higher score
                
                # Only consider this chunk if it meets minimum relevance criteria
                keyword_match_ratio = matched_keywords / len(question_keywords)
                if keyword_match_ratio >= 0.3 and score >= min_threshold:  # At least 30% of keywords must match
                    if score > best_score:
                        best_score = score
                        best_context = chunk
                        # Extract a relevant sentence or passage
                        best_match = self._extract_relevant_passage(chunk, question_keywords)
            
            # Enhanced relevance check - don't answer if confidence is too low
            if best_match and best_score >= min_threshold:
                # Calculate a more conservative confidence score
                confidence = min(0.85, best_score / (len(question_keywords) * 4))
                
                # Additional check: if confidence is very low, don't answer
                if confidence < 0.15:
                    return {
                        'answer': "I couldn't find information related to your question in this document. The document appears to be about a different topic.",
                        'confidence': 0.1,
                        'context': ""
                    }
                
                return {
                    'answer': best_match,
                    'confidence': confidence,
                    'context': best_context
                }
            else:
                # No relevant information found
                return {
                    'answer': "I couldn't find information related to your question in this document. Please make sure your question is about the content of the uploaded PDF.",
                    'confidence': 0.1,
                    'context': ""
                }
                
        except Exception as e:
            raise Exception(f"Error during basic question answering: {str(e)}")
    
    def _extract_keywords(self, question: str) -> List[str]:
        """Extract meaningful keywords from a question"""
        # Remove common question words and punctuation
        stop_words = {'what', 'when', 'where', 'who', 'why', 'how', 'is', 'are', 'was', 'were', 
                     'do', 'does', 'did', 'can', 'could', 'will', 'would', 'should', 'the', 
                     'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
                     'this', 'that', 'these', 'those', 'from', 'by', 'about', 'into', 'through',
                     'during', 'before', 'after', 'above', 'below', 'up', 'down', 'out', 'off',
                     'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there'}
        
        # Clean and split the question
        words = re.findall(r'\b\w+\b', question.lower())
        keywords = []
        
        for word in words:
            if word not in stop_words and len(word) > 2:
                # Skip very common words that don't add much meaning
                if word not in ['like', 'such', 'very', 'much', 'many', 'some', 'more', 'most', 'all']:
                    keywords.append(word)
        
        return keywords
    
    def _extract_relevant_passage(self, text: str, keywords: List[str]) -> str:
        """Extract the most relevant passage from text based on keywords"""
        sentences = re.split(r'[.!?]+', text)
        
        best_sentence = ""
        best_score = 0
        best_keyword_count = 0
        
        # Look for sentences that contain multiple keywords
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 15:  # Skip very short sentences
                continue
                
            sentence_lower = sentence.lower()
            score = 0
            keyword_count = 0
            
            for keyword in keywords:
                if keyword in sentence_lower:
                    score += sentence_lower.count(keyword)
                    keyword_count += 1
            
            # Prefer sentences with more unique keywords
            if keyword_count > best_keyword_count or (keyword_count == best_keyword_count and score > best_score):
                best_score = score
                best_keyword_count = keyword_count
                best_sentence = sentence
        
        # If we found a good sentence, return it
        if best_keyword_count >= 1 and best_sentence:
            return best_sentence
        
        # If no single sentence is good enough, try to find a relevant paragraph
        paragraphs = text.split('\n\n')
        best_paragraph = ""
        best_para_score = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if len(paragraph) < 30:
                continue
                
            paragraph_lower = paragraph.lower()
            score = 0
            para_keyword_count = 0
            
            for keyword in keywords:
                if keyword in paragraph_lower:
                    score += paragraph_lower.count(keyword)
                    para_keyword_count += 1
            
            if para_keyword_count > 0 and score > best_para_score:
                best_para_score = score
                # Return a reasonable excerpt from the paragraph
                if len(paragraph) > 300:
                    # Find the best 300 character excerpt that contains keywords
                    excerpt = self._find_best_excerpt(paragraph, keywords, 300)
                    best_paragraph = excerpt + "..." if excerpt else paragraph[:300] + "..."
                else:
                    best_paragraph = paragraph
        
        return best_paragraph if best_paragraph else "I couldn't find a specific answer to your question in the document."
    
    def _find_best_excerpt(self, text: str, keywords: List[str], max_length: int) -> str:
        """Find the best excerpt from text that contains the most keywords"""
        text_lower = text.lower()
        best_excerpt = ""
        best_score = 0
        
        # Try different starting positions
        for start in range(0, len(text) - max_length + 1, 50):
            excerpt = text[start:start + max_length]
            excerpt_lower = excerpt.lower()
            
            score = 0
            for keyword in keywords:
                if keyword in excerpt_lower:
                    score += excerpt_lower.count(keyword)
            
            if score > best_score:
                best_score = score
                best_excerpt = excerpt
        
        return best_excerpt
    
    def _truncate_context(self, context: str) -> str:
        """
        Truncate context to fit model's maximum input length
        
        Args:
            context: Context text to truncate
            
        Returns:
            Truncated context
        """
        if self.use_ai and self.tokenizer:
            # Tokenize to check length
            tokens = self.tokenizer.encode(context, add_special_tokens=False)
            
            # If context is too long, truncate it
            if len(tokens) > self.max_context_length - 50:  # Reserve space for question and special tokens
                # Truncate tokens and decode back to text
                truncated_tokens = tokens[:self.max_context_length - 50]
                context = self.tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        else:
            # Basic truncation for non-AI mode
            if len(context) > 2000:  # Reasonable limit for basic search
                context = context[:2000]
        
        return context
    
    def batch_answer_questions(self, questions: List[str], text_chunks: List[str]) -> List[Optional[Dict]]:
        """
        Answer multiple questions at once
        
        Args:
            questions: List of questions to answer
            text_chunks: List of text chunks to search for answers
            
        Returns:
            List of answer dictionaries
        """
        answers = []
        
        for question in questions:
            answer = self.answer_question(question, text_chunks)
            answers.append(answer)
        
        return answers
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'max_context_length': self.max_context_length,
            'tokenizer_vocab_size': len(self.tokenizer) if self.tokenizer else 0,
            'model_loaded': self.model is not None
        }
    
    def is_model_ready(self) -> bool:
        """
        Check if the model is ready for inference
        
        Returns:
            True if model is loaded and ready
        """
        return (self.model is not None and 
                self.tokenizer is not None and 
                self.qa_pipeline is not None)
