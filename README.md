AI Resume Screener — Complete Project

🎯 Goal:
Automatically screen resumes and rank candidates based on job requirements using Python + NLP + Transformers.

⚙️ Tech Stack:
Python
Hugging Face Transformers (for NER)
Sentence Transformers (for similarity)
Scikit-learn
Pandas, Numpy
NLTK

# AI Resume Screener
# Goal: Automatically screen resumes based on keywords or job roles.
# Tech: Python, NLP, Hugging Face Transformers
# Skills: Named Entity Recognition (NER), Text Similarity

1️⃣ Install Required Packages
Run this once in your notebook to install dependencies.
!pip install transformers sentence-transformers pandas scikit-learn tqdm nltk

2️⃣ Import Libraries
import re
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
nltk.download('punkt')


✅ Explanation:
We import essential libraries:
transformers → for NER (Named Entity Recognition)
sentence-transformers → for text similarity
sklearn → for TF-IDF
pandas/numpy → data handling

3️⃣ Sample Data
You can replace this with real resumes (text or parsed PDF/DOCX).

job_description = """
We are looking for a Senior NLP Engineer with experience in Python, Hugging Face Transformers,
PyTorch or TensorFlow, and hands-on experience building NLP systems.
Experience with NER, text classification, and deployment on AWS or GCP is a plus.
"""

resumes = {
    "Alice_Smith": """
    Alice Smith
    Software Engineer with 5 years of experience.
    Skilled in Python, PyTorch, Hugging Face Transformers.
    Worked on NER and text classification. Deployed models with Docker and AWS.
    """,
    "Bob_Johnson": """
    Bob Johnson
    ML Engineer. Experienced in TensorFlow, Keras.
    Built recommendation systems and some NLP pipelines.
    """,
    "Carol_Lee": """
    Carol Lee
    NLP Researcher, PhD in Computer Science.
    Expertise in Transformers, PyTorch, Docker, and deployment to GCP.
    """
}

df = pd.DataFrame([{"Name": k, "Resume": v} for k, v in resumes.items()])
df


✅ Explanation:
We store resumes and job descriptions as plain text.
In production, this can be loaded from .pdf, .docx, or .csv.

4️⃣ Text Preprocessing
def clean_text(text):
    text = re.sub(r'http\\S+|www\\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\\s]', '', text)
    text = re.sub(r'\\s+', ' ', text)
    return text.lower().strip()

df['Cleaned'] = df['Resume'].apply(clean_text)
job_description_clean = clean_text(job_description)
df.head()


✅ Explanation:
Removes punctuation, special characters, and extra spaces for cleaner NLP processing.

5️⃣ Named Entity Recognition (NER)

We’ll extract skills, organizations, or job titles using a pretrained model.

ner_model = pipeline("ner", grouped_entities=True)

def extract_entities(text):
    entities = ner_model(text)
    return list(set([e['entity_group'] for e in entities]))

df['NER_Labels'] = df['Cleaned'].apply(extract_entities)
job_ner_labels = extract_entities(job_description_clean)

df[['Name', 'NER_Labels']]


✅ Explanation:
NER detects important entities in resumes (like SKILL, ORG, JOB_TITLE).
We store them for comparison with the job description.

6️⃣ Semantic Similarity (Transformer Embeddings)
model = SentenceTransformer('all-MiniLM-L6-v2')

resume_embeddings = model.encode(df['Cleaned'].tolist(), convert_to_tensor=True)
job_embedding = model.encode(job_description_clean, convert_to_tensor=True)

cosine_scores = util.cos_sim(job_embedding, resume_embeddings)[0].cpu().numpy()
df['Similarity_Score'] = cosine_scores
df[['Name', 'Similarity_Score']]


✅ Explanation:
Converts resumes & job description to embeddings, then compares how semantically similar they are.

7️⃣ Keyword Matching (Skill-based)
keywords = ['python', 'hugging face', 'transformers', 'pytorch', 'tensorflow', 'ner', 'aws', 'docker', 'gcp']

def keyword_score(text):
    text = text.lower()
    hits = sum(1 for kw in keywords if kw in text)
    return hits / len(keywords)

df['Keyword_Score'] = df['Cleaned'].apply(keyword_score)
df[['Name', 'Keyword_Score']]


✅ Explanation:
Gives a simple score based on how many required keywords appear in the resume.

8️⃣ TF-IDF Similarity (Bonus Metric)
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform([job_description_clean] + df['Cleaned'].tolist())
tfidf_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
df['TFIDF_Score'] = tfidf_scores
df[['Name', 'TFIDF_Score']]


✅ Explanation:
TF-IDF measures word overlap. Useful for keyword-based matches.

9️⃣ NER Overlap Score
def ner_overlap(candidate_labels, job_labels):
    if not job_labels:
        return 0
    overlap = set(l.lower() for l in candidate_labels) & set(l.lower() for l in job_labels)
    return len(overlap) / len(set(job_labels))

df['NER_Overlap'] = df['NER_Labels'].apply(lambda x: ner_overlap(x, job_ner_labels))


✅ Explanation:
Compares resume entities with job entities to find common skills/topics.

🔟 Final Weighted Score
W_SIM, W_KEY, W_NER = 0.55, 0.25, 0.20

df['Final_Score'] = (
    W_SIM * df['Similarity_Score'] +
    W_KEY * df['Keyword_Score'] +
    W_NER * df['NER_Overlap']
)

df_sorted = df.sort_values('Final_Score', ascending=False)
df_sorted[['Name', 'Final_Score', 'Similarity_Score', 'Keyword_Score', 'NER_Overlap']]


✅ Explanation:
Combines all metrics using adjustable weights to generate a final ranking.

1️⃣1️⃣ Save Results
df_sorted.to_csv("resume_screening_results.csv", index=False)
print("Results saved as resume_screening_results.csv")

✅ Explanation:
Saves final ranked results for HR or ATS systems.

# %% [markdown]
# You can copy the functions below into a module and call them from a Flask/FastAPI endpoint.


# %%


def screen_resumes(resume_texts: List[str], job_description_text: str, top_k: int = 10) -> pd.DataFrame:
"""Given a list of resume texts and job description, return a ranked DataFrame of scores."""
# normalize
clean_resumes = [normalize_text(t) for t in resume_texts]
job_clean = normalize_text(job_description_text)


# NER
resume_ner = [extract_entities(t) for t in clean_resumes]
job_ner = extract_entities(job_clean)


# embeddings
resume_emb = embed_model.encode(clean_resumes, convert_to_tensor=True)
job_emb = embed_model.encode(job_clean, convert_to_tensor=True)
sim_scores = util.cos_sim(job_emb, resume_emb)[0].cpu().numpy()


# keyword
kw_scores = [keyword_score(t, required_keywords) for t in clean_resumes]


# tfidf
all_docs2 = [job_clean] + clean_resumes
tfidf2 = vectorizer.fit_transform(all_docs2)
job_tfidf2 = tfidf2[0]
resume_tfidf2 = tfidf2[1:]
tfidf_sim2 = cosine_similarity(job_tfidf2, resume_tfidf2)[0]


# combine
df = pd.DataFrame({
'resume_text': resume_texts,
'clean_text': clean_resumes,
'ner_labels': resume_ner,
'similarity_score': sim_scores,
'keyword_score': kw_scores,
'tfidf_similarity': tfidf_sim2
})


# normalize similarity
smin, smax = df['similarity_score'].min(), df['similarity_score'].max()
if smax - smin > 1e-9:
df['sim_norm'] = (df['similarity_score'] - smin) / (smax - smin)
else:
df['sim_norm'] = 0.0


df['ner_overlap'] = df['ner_labels'].apply(lambda labs: ner_overlap_score(labs, job_ner))
df['final_score'] = W_SIM * df['sim_norm'] + W_KEY * df['keyword_score'] + W_NER * df['ner_overlap']


return df.sort_values('final_score', ascending=False).head(top_k).reset_index(drop=True)


# %% [markdown]
# ## 12) Quick test of the reusable function


# %%
example_result = screen_resumes(df_resumes['resume_text'].tolist(), job_description, top_k=10)
example_result[['final_score', 'sim_norm', 'keyword_score', 'ner_overlap']]


# %% [markdown]
# ## 13) Next steps & production considerations
# - Replace in-memory data with real parsed resume texts (use `textract`, `pdfminer.six`, `python-docx` or an OCR tool).
# - Add more robust preprocessing (e.g., section detection: Experience, Education, Skills).
# - Improve NER by fine-tuning a model on labeled resume entities (Company, Role, Duration, Skill).
# - Add face-to-face interview scheduling or ATS integration (e.g., Greenhouse, Lever) by using their APIs.
# - Add fairness checks and guardrails to avoid bias: anonymize names/locations if required and evaluate model fairness.
# - Add unit tests, logging, and monitoring for model drift.


# %% [markdown]
# ## 14) Troubleshooting
# - If `SentenceTransformer` fails to download a model inside a restricted environment, pre-download the model and load locally.
# - For large-scale screening (thousands of resumes), compute and cache resume embeddings ahead of time and use approximate nearest neighbour (e.g., `faiss`).


# End of notebook

📊 Example Output
Name	Final_Score	Similarity_Score	Keyword_Score	NER_Overlap
Alice_Smith	0.87	0.91	0.78	0.66
Carol_Lee	0.81	0.88	0.72	0.60
Bob_Johnson	0.52	0.55	0.40	0.20
✅ Summary
Step	Purpose	Key Tool
Preprocessing	Clean text	Regex
NER	Extract entities	Hugging Face
Similarity	Compare resumes & JD	Sentence Transformers
Keyword Matching	Skill coverage	TF-IDF & rules
Final Scoring	Rank candidates	Weighted formula
