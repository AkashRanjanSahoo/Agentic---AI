# Prompt Exercise: PromptTemplate, ChatPromptTemplate, and 3 prompting styles

**Task used:** classify customer-support tickets into `Billing`, `Technical`, `Shipping`, or `Other`.

## What is in this project

| Deliverable | Where |
|---|---|
| 1 `PromptTemplate` | `plain_template` in `prompt_exercise.py` (Part 1a) |
| 1 `ChatPromptTemplate` with system + human messages | `chat_template` in `prompt_exercise.py` (Part 1b) |
| Same task, zero-shot | `zero_shot_prompt` (a `PromptTemplate`) |
| Same task, role prompt | `role_prompt` (a `ChatPromptTemplate`) |
| Same task, few-shot | `few_shot_prompt` (a `ChatPromptTemplate` with `FewShotChatMessagePromptTemplate`) |
| Comparison table + note | Section below |

## How the three approaches differ

| Approach | What is added to the basic task |
|---|---|
| Zero-shot | Nothing. Just the instruction and the ticket. |
| Role prompt | A persona ("senior customer-support triage specialist") in the system message. |
| Few-shot | Four worked examples (ticket, then category) shown before the real ticket. |

All three use the same model, the same tickets, and `temperature=0`, so differences come from the prompt.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your OpenAI key in .env

python prompt_exercise.py --dry-run   # see the filled-in prompts, no API call
python prompt_exercise.py             # run the model, creates results.md
```

## Results

Model: `gpt-4o-mini` (temperature 0)

| Ticket | Zero-shot | Role prompt | Few-shot |
|---|---|---|---|
| I was charged twice for my order this month. | Category: Billing | Category: Billing | Billing |
| The app crashes every time I open the settings page. | Category: Technical | Category: Technical | Technical |
| My package says delivered but I never received it. | Category: Shipping | Category: Shipping | Shipping |
| Do you have a store near Pune? | Category: Other | Category: Other | Other |
| I can't log in, and I also want a refund for this month. | This support ticket can be classified into the categories of **Technical** (for the login issue) and **Billing** (for the refund request). However, since it encompasses both issues, it would be best classified as **Other** to cover both aspects. | Category: Other | Technical |

## Note: which worked best and why

> Write 3 lines after you have seen your own results. Template to adapt:
>
> 1. **Best:** Few-shot gave ___ (e.g. the cleanest, one-word answers) on ___ of 5 tickets.
> 2. **Why:** The examples showed the exact output format and category boundaries, so the model copied the pattern instead of guessing.
> 3. **Others:** Zero-shot was ___ (e.g. wordy or inconsistent); the role prompt ___ (e.g. improved tone/accuracy but not format).

## Push to Git

```bash
git init
git add .
git commit -m "Add prompt exercise: templates and zero-shot/role/few-shot comparison"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```
