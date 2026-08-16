LeadQualifier

LeadQualifier is a small machine learning project for scoring sales leads from CSV data.

The project uses a Random Forest model to estimate how likely a lead is to convert, then uses a small language model to generate a short recommendation for the highest-scoring leads.

I built it mainly to experiment with combining traditional machine learning, text embeddings, an LLM, and a simple API in one project.

How it works

The input is a CSV file containing lead information such as:

Lead source
Lead origin
Last activity
Occupation
City
Website visits
Time spent on the website
Page views
The data goes through three main steps:

Numeric and categorical features are prepared for the model.
Text fields are converted into embeddings using all-MiniLM-L6-v2.
A Random Forest classifier predicts the probability of conversion.
The probability is converted to a score from 0 to 100.

For the top leads, Qwen2.5-0.5B-Instruct generates a short summary and a suggested next action for the sales representative.

CSV

 |

 v

Preprocessing

 |

 +---- Numeric features

 |

 +---- One-hot encoded categorical features

 |

 +---- Text embeddings

 |

 v

Random Forest

 |

 v

Lead score

 |

 v

Qwen

 |

 v

Sales recommendation

Project structure

.

├── data/

│   └── Leads.csv

│

├── llm/

│   └── insights.py

│

├── ml/

│   ├── features.py

│   ├── scorer.py

│   └── model.joblib

│

├── index.html

├── main.py

├── train_model.py

└── test_llm.py

ml/features.py

Contains the preprocessing and feature-building logic.

It handles:

Missing numeric values
Missing categorical values
One-hot encoding
Text preparation
Sentence embeddings
The categorical columns used during training are saved with the model so that uploaded data uses the same feature layout during inference.

ml/scorer.py

Contains the LeadScorer class.

It is responsible for:

Loading the sentence embedding model
Training the Random Forest
Evaluating the classifier
Scoring new leads
Saving and loading the trained model
llm/insights.py

Uses Qwen to generate a short recommendation based on the lead score and a few lead attributes.

The LLM does not calculate the lead score. It only produces the text shown after scoring.

main.py

FastAPI backend used by the web interface.

The /score endpoint accepts a CSV file, scores the leads, sorts them by score, and generates recommendations for the top results.

index.html

A simple frontend for uploading a CSV file and displaying the results.

Setup

Python 3.10+ is recommended.

Create a virtual environment:

python -m venv .venv

Activate it on Windows:

.venv\Scripts\activate

On Linux or macOS:

source .venv/bin/activate

Install the required packages:

pip install pandas numpy scikit-learn sentence-transformers transformers torch fastapi uvicorn python-multipart joblib accelerate

Training the model

Place the dataset at:

data/Leads.csv

Then run:

python train_model.py

The script prints the ROC-AUC and classification report and saves the trained model to:

ml/model.joblib

If the preprocessing logic or selected features are changed, the model should be trained again.

Running the API

Start FastAPI with:

uvicorn main:app --reload

The API will run locally at:

http://127.0.0.1:8000

FastAPI documentation is available at:

http://127.0.0.1:8000/docs

Running the frontend

Open index.html using a local web server.

For example:

python -m http.server 5500

Then open:

http://127.0.0.1:5500

Select a CSV file and click Score leads.

API example

The main endpoint is:

POST /score

It accepts a CSV file and an optional top_n parameter.

Example:

curl -X POST \

  "http://127.0.0.1:8000/score?top_n=10" \

  -F "file=@data/Leads.csv"

A response looks roughly like this:

{

  "summary": {

    "total_leads": 100,

    "high_priority": 18,

    "medium_priority": 37,

    "low_priority": 45

  },

  "leads": [

    {

      "rank": 1,

      "score": 91,

      "priority": "High",

      "recommendation": "Summary: ...\nAction: ..."

    }

  ]

}

Models used

Lead scoring

RandomForestClassifier from scikit-learn.

The model uses a combination of:

Numeric features
One-hot encoded categorical features
Sentence embeddings
Text embeddings

sentence-transformers/all-MiniLM-L6-v2

Recommendation generation

Qwen/Qwen2.5-0.5B-Instruct

Current limitations

This is still a learning project rather than a production sales system.

A few areas that could be improved:

Move more of the preprocessing into a scikit-learn pipeline
Store preprocessing statistics learned only from the training set
Add stronger CSV validation
Batch LLM generation instead of generating recommendations one at a time
Add tests for the API and preprocessing code
Add model and data versioning
Monitor unseen categories and data drift
Add authentication and stricter CORS settings before deployment
Why I built it

I wanted to build something that goes beyond training a model in a notebook.

The main goal was to connect the different parts of a small ML application:

data preparation

→ model training

→ model persistence

→ API inference

→ LLM-generated insights

→ frontend

This also helped me understand some practical issues that do not usually appear during model training alone, especially keeping preprocessing consistent between training and inference.

