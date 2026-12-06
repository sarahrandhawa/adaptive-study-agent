# Application architecture

## Identity and course scope

Streamlit authenticates the student with Google OIDC and calls FastAPI with the Google subject, optional identity metadata, and a server-side shared key. The API validates the key and maps the provider and subject to an internal user ID. Business queries use this ID and enforce course ownership. Pinecone searches and deletes use a per-user namespace, and searches also filter by course ID.

## Ingestion and retrieval

Streamlit extracts text from PDF and TXT uploads. `ingest.py` splits text, stores document and chunk records in PostgreSQL, and writes embeddings to Pinecone. An identical re-upload is unchanged. Uploading a new version retires the previous document.

`retrieve.py` over-fetches candidates from Pinecone and checks their chunk IDs against PostgreSQL through `sources.py`. A live chunk belongs to the requested user and course, has an active document and a non-archived course, and has no deletion marker. `/ask` uses those chunks in its grounding prompt and returns a structured answer with confidence, source indicators, and request metrics. The model is instructed to flag insufficient material.

Document deletion or replacement retires the old records in PostgreSQL before the vector purge. This keeps stale vectors from reaching prompts when a purge fails. Repeating a delete or running the purge script retries pending work. Grading, quiz selection, and question listings require at least one live source. Historical scores still count in progress, and recent activity hides question text once its sources are gone.

## Question generation

`POST /quiz` checks course ownership, finds or creates the topic, and runs the adaptive selector. When an existing question wins, the API returns it directly. Otherwise it retrieves up to five live chunks and asks OpenAI for a structured short-answer draft. A usable draft has a question, reference answer, and key points. `study.py` saves the question, its rubric, topic, and source links in PostgreSQL. It reports insufficient study material when retrieval or draft validation cannot support a question.

## Grading and persistence

`POST /grade` loads the student's saved question and surviving source context. The model scores the answer against the stored rubric. The service rejects missing or non-finite scores, clamps finite scores to the interval from 0 to 1, and assigns the verdict in code. A score of at least 0.85 is correct, one of at least 0.35 is partially correct, and a lower score is incorrect.

A transaction appends the result to `attempts` and updates `question_state` under a per-user, per-question advisory lock. The attempts table holds historical submissions; `question_state` holds the latest summary, count, streak, and mastery. The optional client-generated `submission_id` is unique per user. Reusing it for the same question returns the recorded grade and the current state summary. Reusing it for another question fails. Old clients can omit the ID and each request then records a new attempt.

## Adaptive selection and progress

Question mastery starts at 0.5 and updates to `0.6 × prior mastery + 0.4 × score`. Topic mastery is the mean for answered questions in that topic. The selector uses 0.5 for a topic with no attempts, while the dashboard labels it *not practiced*.

Lower priority values come first. For an answered question, the priority is its mastery plus a recency penalty that decays linearly from 0.5 to zero over 24 hours. Unanswered and hypothetical new questions use half the topic mastery. When a question is available, generation occurs only if the hypothetical question has strictly lower priority.

The dashboard aggregates existing state and attempts into course and topic mastery, focus topics, average score, and recent activity. The question bank displays saved questions and rubrics without a model call.

## Known limitations

- The API trusts identity headers from the Streamlit server based on the shared key. Database row-level security is enabled without user-facing policies, so the application enforces ownership.
- A retry sent while a grade is still in flight can issue a second model call. Persistence still deduplicates the submission.
- Archived courses retain vectors. A failed ingest can leave orphan vectors outside the document-based purge script's scope. Retrieval rechecks liveness in both cases.
- Practice uses recency-based scheduling. The existing `next_due_at` column is reserved. The `usage_daily` table has no active application writer.
- Generated questions can be similar to existing ones. Reviewing a rubric in the bank can influence future practice scores.
- Model grounding and grading still depend on prompt instructions and would benefit from broader adversarial evaluation. Automated UI coverage focuses on the progress and question bank views.
