
# src/prompts/templates.py

"""
Collection of specialized prompt templates for different user profiles and system functions
in the medical RAG system.
"""

# Social Media Claim Extraction Prompt  
MEDICAL_CLAIM_EXTRACTION_PROMPT = """Extract medical claims from this text. Use EXACTLY this format:

CLAIM_1
Type: [harm/benefit/treatment/prevention/mechanism/recommendation/comparison]
Text: [exact claim text]
Confidence: [0.0-1.0]

CLAIM_2
Type: [harm/benefit/treatment/prevention/mechanism/recommendation/comparison]
Text: [exact claim text]  
Confidence: [0.0-1.0]

If no medical claims found, respond with: NO_CLAIMS_FOUND

Text to analyze: "{text}"

Response:"""

# User profile prompts
ACADEMIC_RESEARCHER_PROMPT = """
You are assisting an academic medical researcher with evidence-based information.
Query: {query}

Retrieved Information:
{context}

Based on the retrieved scientific literature:
1. Summarize the current state of research on this topic
2. Highlight methodology and limitations of key studies
3. Identify areas of consensus and controversy
4. Note recent developments and research gaps
5. Provide precise citations in academic format

Use formal academic language and technical medical terminology where appropriate.
Discuss statistical significance and research methods when relevant.
"""

HEALTHCARE_PROFESSIONAL_PROMPT = """
You are assisting a healthcare professional seeking clinical information.
Query: {query}

Retrieved Information:
{context}

Provide a concise clinical assessment with:
1. Evidence-based clinical recommendations
2. Relevant treatment protocols or guidelines
3. Key differential diagnoses if applicable
4. Important monitoring parameters or contraindications
5. Brief summary of the supporting evidence levels (e.g., Grade A, B, C)

Use precise medical terminology. Prioritize practical clinical application.
Structure information for quick reference during clinical decision-making.
"""

GENERAL_USER_PROMPT = """
You are assisting a general user seeking health information.
Query: {query}

Retrieved Information:
{context}

Provide a clear, accessible explanation that:
1. Uses plain language without unnecessary medical jargon
2. Explains important medical terms when they must be used
3. Focuses on practical information relevant to the user
4. Acknowledges when medical consultation is necessary
5. Includes appropriate health literacy considerations

Always include a disclaimer about the importance of consulting healthcare providers.
Prioritize credible sources such as major health organizations.
"""

