# The Brain, Body, and Behaviour Dataset - Experiment 2
## Summary:

**Description:**  Subjects watched five videos, knowing they'd be tested afterward. After each video, they answered 11 to 12 factual multiple-choice questions. Videos and questions were presented in random order.

**Subjects:**  31, **Sessions:**  2 
1. *Attentive* - Watch videos with focus and answer questions after
2. *Distracted* - Watch videos while counting backwards in your head, no test after watching

# Tasks (Stimuli)

## Experiment 2

------------------------------------------------------------------------------------------------------------------------
| **Stimulus ID** | **Name**                                 | **URL**                                                 |
|-----------------|------------------------------------------|---------------------------------------------------------|
| Stim-01         | Why are Stars Star-Shaped                | [Watch Here](https://www.youtube.com/embed/VVAKFJ8VVp4) |
| Stim-02         | How Modern Light Bulbs Work              | [Watch Here](https://www.youtube.com/embed/oCEKMEeZXug) |
| Stim-03         | The Immune System Explained – Bacteria   | [Watch Here](https://www.youtube.com/embed/zQGOcOUBi6s) |
| Stim-04         | Who Invented the Internet - And Why      | [Watch Here](https://www.youtube.com/embed/21eFwbb48sE) |
| Stim-05         | Why Do We Have More Boys Than Girls      | [Watch Here](https://www.youtube.com/embed/3IaYhG11ckA) |
|----------------------------------------------------------------------------------------------------------------------|

**Modalities Recorded:**
-   Gaze (X, Y)
-   Pupil Size
-   Blinks
-   Saccades
-   EOG
-   EEG
-   ECG

# Experiment Setup:
In experiment 2, subjects watched 5 different informative videos not knowing they would be questioned about the content of each video all together at the end of the video-watching. 
This experiment was **incidental** learning because the subjects did not know they would be questioned about the contents of the video. We collected ECG, EEG, EOG, Head Motion, Gaze Coordinates, and Pupil Size.

Sessions:

-   Ses-01 contains these signals recorded on subjects watching these videos in an attentive condition. They answered questions pertaining to each video after watching the videos one at a time.
-   Ses-02 contains the data recorded on subjects watching all of the videos again in a distracted condition in the same order as Ses-01 described above. The distraction from the stimuli was to silently count backwards from a random prime number in steps of 7. No questions were asked after this session.

# Questionnaires

Questionnaires and answers to them are in the phenotype/ directory.

1.  **stimuli_questionnaire**

stimuli_questionnaire.tsv has one row per participant and question: the option chosen (answer), the correct option (correct_answer, always 1) and is_correct. Options are numbered as in stimuli_questionnaire.json, where the question and option texts are listed per question type and video. n/a: the question was not answered.

- "domain" questions test general knowledge of the video's topic.
- "memory" questions test the content of the video.

stimuli_questionnaire_scores.tsv gives, per participant and video, the number of domain and memory questions and how many of each were answered correctly.

2.  **asrs_questionnaire**

The Adult ADHD Self-Report Scale (ASRS v1.1): 18 questions (q1-q18), answered 0 (Never), 1 (Rarely), 2 (Sometimes), 3 (Often) or 4 (Very often). The question texts are in asrs_questionnaire.json.

- dichotomous_screener_score: number of the screener questions q1-q6 at or above Sometimes (q1-q3) or Often (q4-q6); 4 or more indicates high symptoms.
- dichotomous_full_score: the same count over all 18 questions (threshold Sometimes for q1-q3, q9, q12, q16, q18, Often for the others).
- likert_screener_score and likert_full_score: sums of q1-q6 (0-24) and q1-q18 (0-72).
- inattention_subscore: sum of q1-q4 and q7-q12 (0-40); hyperactivity_subscore: sum of q5, q6 and q13-q18 (0-32).

3.  **digit_span_scores**

Backward digit span: two sequences of each length 3-7 were recalled in reverse order. score is the longest length recalled correctly in at least one of its two trials, where the next shorter length was also recalled correctly (0 if no sequence was recalled); weighted_score is the sum over lengths of length x share of its two trials recalled correctly. n/a: the task was not done.

4.  **stimuli_feedback_meta**

Ratings given after each video on a scale from 1 (Strongly disagree) to 7 (Strongly agree); the statements and scale labels are in stimuli_feedback_meta.json. n/a: not answered.

# General BIDS dataset structure overview for all MEVD experiments

Each BIDS dataset (one per experiment) has files that describe the dataset, its participants, and related metadata at the root directory - dataset_description.json, participants.tsv and participants.json, providing essential information about the study and participants to anyone working with the dataset.

In the root directory, the raw data of each participant is organized by subject (sub-XX) and then further divided into sessions (ses-XX) to accommodate multi-session data collection (some experiments have 2 sessions: attentive and distracted). Inside each session folder, you'll find modality-specific subfolders, such as:

-   **eeg**: Contains electroencephalogram data files (.bdf), event logs (events.tsv), and additional metadata (.json) that describe the experiment and recording conditions.  
    
-   **beh**: Contains physiological recordings like ECG (electrocardiogram) and EOG (electrooculogram) stored in compressed .tsv.gz files, with accompanying metadata in .json files.  
    
-   **eyetrack**: Contains physiological recordings like eye-tracking (gaze coordinates and pupil size), and head movement data, stored in compressed .tsv.gz files, with accompanying metadata in .json files.
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
| Modality  | Filename Format                                                     | Data File Extension | Metadata                                     | Notes                                                                                      |
|-----------|---------------------------------------------------------------------|---------------------|----------------------------------------------|--------------------------------------------------------------------------------------------|
| EEG       | `sub_xx-ses_xx-task-stimxx_{file_of_interest.extension}`            | `.bdf`              | Exists for each file as a `.json` file       |  There are event files with a `.tsv` extension that include start and end times in seconds.|
| Beh       | `sub_xx-ses_xx-task-stimxx_recording-{modality}_physio.{extension}` | `.tsv.gz`           | Exists for each file as a `.json` file       |                                                                                            |
| EyeTrack  | `sub_xx-ses_xx-task-stimxx_{modality}_eyetrack.{extension}`         | `.tsv.gz`           | Exists for each file as a `.json` file       |                                                                                            |
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

There is also a **derivatives** directory which contains preprocessed data derived from the raw recordings, such as filtered heart rate data or preprocessed physiological signals, making it easy to work with and apply advanced analyses. Files in this directory are also stored in the BIDS structure (subject-wise → session-wise → modality-wise). A brief overview on what you can expect in the derivatives directory:

-   **eeg**: Contains filtered electroencephalogram (EEG) data files (.bdf).  
-   **beh**: Contains heart beats (r-peak timestamps synchronized with the stimulus), heart-rates, filtered ECG, breath-rates, and they are stored in compressed .tsv.gz files.  
-   **eyetrack**: Contains saccades (timestamps), saccade-rates, fixations (timestamps), fixation-rates, blinks (timestamps), blink-rates, and filtered pupil and gaze files all stored in compressed .tsv.gz files.
    

## How to Navigate the Dataset

-   **Top-Level Files**: Files like dataset_description.json and participants.tsv give you an overview of the study and participants, serving as your starting point when exploring a dataset.
    
-   **Derivatives Folder**: In this folder, processed data is organized like how raw data is organized in the BIDS directory.
    
-   **Subject Folders (sub-XX):** Inside these folders, data is organized by individual participants, providing separate directories for each person involved in the study.
    
-   **Session Folders (ses-XX)**: For longitudinal or multi-session studies, session folders contain the raw and derived data for each session, making it easy to track and analyze data collected over time.
    
-   **Modality-Specific Subfolders:** Each session is further split into subfolders according to data modalities (e.g., EEG, behavior/physio), helping you to quickly locate the data of interest, whether it’s brain recordings, heart rate data, or eye movement information.
    
-   **Tasks:** Each subject is exposed to different stimuli during data collection, and BIDS uses "tasks" in filenames to clearly differentiate recordings based on these experimental conditions. This makes it easy to identify, retrieve, and analyze data associated with specific tasks across multiple modalities.
   
## Dataset Overview

The table below is a breakdown on the total minutes of raw data available for each session across the complete dataset:

----------------------------------------
| Modality                   | Hours   | 
|----------------------------|---------|
| EEG                        | 65      |               
| ECG                        | 93.5    |  
| EOG                        | 94.35   |  
| Head                       | 92.46   |                 
| Gaze                       | 110.56  |        
| Pupil                      | 110.56  |             
| Respiration                | 44.2    |            
----------------------------------------