<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D683 – ADVANCED AI AND ML

Welcome to Advanced AI and ML!

#C1-------------------------------------------------------------------------------------------------------------

Requirements:
 Software - Visual Studio Code
            Python 3.14
            Python Libraries including pandas, scikit-learn, numpy, joblib

 Hardware - Machine running windows, MacOS, or linux
            Multi-Core 64-bit Processor
            Minimum of 8 GB RAM
            Minimum 1 GB free storage

#C2-------------------------------------------------------------------------------------------------------------

Instructions:

1. Clone to local machine:
        git clone <https://gitlab.com/wgu-gitlab-environment/student-repos/kminne4/d683-advanced-ai-and-ml.git>
        cd d683-advanced-ai-and-ml

2. Install python libraries necessary:
        pip install pandas scikit-learn numpy joblib

3. Ensure dataset is in right location:
        Place dataset file in data/raw/loanapproval.csv if it is not already

4. Data preprocessing:
        Run preprocess.py which creates the output file at data/processed/loan_processed.csv

5. Train base model
        Run train.py which creates output model file at models/baseline_logreg.joblib

6. Model Optimization:
        Run tune.py which creates output optimized model file at models/tuned_logreg.joblib
7. Output:
        Program will print evaluation metrics that look like this:
                                                                Accuracy : 0.8700
                                                                Precision : 0.9348
                                                                Recall : 0.8836

                                                                F1 Score : 0.9085
