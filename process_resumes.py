import pandas as pd
import requests
import pypdf
import io
import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure the Gemini API
try:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file or environment variables.")
    genai.configure(api_key=api_key)
except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    exit()

# --- Configuration ---
INPUT_EXCEL_FILE = 'Rubix_Registrations.xlsx'
OUTPUT_EXCEL_FILE = 'Team_Scores.xlsx'
ABOUT_FILE = 'about.txt'
MODEL_NAME = 'gemini-2.5-flash'

# --- Function to get the evaluation prompt ---
def get_prompt():
    try:
        with open(ABOUT_FILE, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Error: The file {ABOUT_FILE} was not found.")
        exit()
    except Exception as e:
        print(f"Error reading {ABOUT_FILE}: {e}")
        exit()

# --- Function to download and extract text from PDF ---
def extract_text_from_resume(url):
    if not isinstance(url, str) or not url.startswith('http'):
        return None, "Invalid URL"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()  # Raise an exception for bad status codes
        
        with io.BytesIO(response.content) as f:
            reader = pypdf.PdfReader(f)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
        return text, None
    except requests.exceptions.RequestException as e:
        return None, f"Network error: {e}"
    except pypdf.errors.PdfReadError:
        return None, "Could not read the PDF file. It might be corrupt or not a PDF."
    except Exception as e:
        return None, f"An unexpected error occurred: {e}"

# --- Function to get score from Gemini API ---
def get_gemini_score(resume_text, prompt):
    if not resume_text or not resume_text.strip():
        return None, "Resume text is empty or contains only whitespace."
        
    model = genai.GenerativeModel(MODEL_NAME)
    full_prompt = f"{prompt}\n\nRESUME_TEXT:\n<<<{resume_text}>>>"
    
    try:
        # Set temperature to 0 for deterministic output
        generation_config = {"temperature": 0.0}
        response = model.generate_content(full_prompt, generation_config=generation_config)
        
        # Clean the response to extract only the JSON part
        cleaned_response = response.text.strip()
        if cleaned_response.startswith("```json"):
            cleaned_response = cleaned_response[7:]
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response[:-3]
        
        return json.loads(cleaned_response), None
    except Exception as e:
        return None, f"Gemini API call failed: {e}"

# --- Main processing logic ---
def main():
    # 1. Read prompt and input excel
    prompt = get_prompt()
    try:
        # Limit to first 14 rows as previously requested
        df = pd.read_excel(INPUT_EXCEL_FILE).head(14)
    except FileNotFoundError:
        print(f"Error: Input file '{INPUT_EXCEL_FILE}' not found.")
        return
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return

    # 2. Process each participant with caching
    individual_results = []
    resume_cache = {}  # Cache to store results for processed resume URLs
    leader_domains = {}  # Store leader's domain rankings for each team
    print(f"Found {len(df)} participants. Starting evaluation...")

    for index, row in df.iterrows():
        team_name = row.get('Team Name')
        user_type = row.get('User Type')
        user_name = row.get('Name')
        resume_url = row.get('Resume')

        print(f"Processing {index + 1}/{len(df)}: {user_name} ({team_name})")

        if pd.isna(resume_url):
            print("  -> Skipping: No resume URL provided.")
            continue

        # Check cache first
        if resume_url in resume_cache:
            print(f"  -> Using cached score for {resume_url}")
            score_data = resume_cache[resume_url]
        else:
            # If not in cache, process it
            resume_text, error = extract_text_from_resume(resume_url)
            if error:
                print(f"  -> Skipping: Could not process resume. Reason: {error}")
                continue

            score_data, error = get_gemini_score(resume_text, prompt)
            if error:
                print(f"  -> Skipping: Could not get score. Reason: {error}")
                continue
            
            # Store the new score in the cache
            resume_cache[resume_url] = score_data
            print(f"  -> Success: Scored {score_data.get('score')} (New)")

        # If the user is a leader, store their ranked domains
        if user_type == 'Leader':
            ranked_domains = score_data.get('domains_ranked')
            leader_domains[team_name] = ranked_domains if ranked_domains is not None else []

        # Flatten the score data for the DataFrame
        result = {
            'Team Name': team_name,
            'Name': user_name,
            'User Type': user_type,
            'Score': score_data.get('score'),
            'Technical Skills': score_data.get('breakdown', {}).get('technical_skills'),
            'Project Depth': score_data.get('breakdown', {}).get('project_depth'),
            'Hackathon Potential': score_data.get('breakdown', {}).get('hackathon_potential'),
            'Reasoning': score_data.get('reasoning'),
            'Resume URL': resume_url
        }
        individual_results.append(result)

    if not individual_results:
        print("No participants could be scored. Exiting.")
        return

    # 3. Calculate Team Scores
    results_df = pd.DataFrame(individual_results)
    team_scores = []
    for name, group in results_df.groupby('Team Name'):
        leader_score = group[group['User Type'] == 'Leader']['Score'].max()
        member_scores = group[group['User Type'] == 'Member']['Score']
        
        avg_member_score = member_scores.mean() if not member_scores.empty else 0
        
        if pd.isna(leader_score):
            leader_score = 0

        final_score = (leader_score * 1.4 + avg_member_score * 1.0) / 2.4
        
        team_domains = leader_domains.get(name, [None] * 4)

        team_scores.append({
            'Team Name': name,
            'Team Score': final_score,
            'Leader Score': leader_score,
            'Average Member Score': avg_member_score,
            'Team Size': len(group),
            '1st Domain': team_domains[0] if len(team_domains) > 0 else None,
            '2nd Domain': team_domains[1] if len(team_domains) > 1 else None,
            '3rd Domain': team_domains[2] if len(team_domains) > 2 else None,
            '4th Domain': team_domains[3] if len(team_domains) > 3 else None
        })

    team_scores_df = pd.DataFrame(team_scores).sort_values(by='Team Score', ascending=False)

    # 4. Write to output Excel file
    try:
        with pd.ExcelWriter(OUTPUT_EXCEL_FILE, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='Individual Results', index=False)
            team_scores_df.to_excel(writer, sheet_name='Team Rankings', index=False)
        print(f"\nEvaluation complete. Results saved to '{OUTPUT_EXCEL_FILE}'.")
    except Exception as e:
        print(f"\nError writing to Excel file: {e}")

if __name__ == "__main__":
    main()
