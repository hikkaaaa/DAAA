set up the backend:
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r ../requirements.txt


set up the frontend: 
cd frontend
source venv/bin/activate
pip install -r ../requirements.txt 

run the backend: 
cd backend
uvicorn main:app --reload

run the frontend: 
cd frontend
streamlit run app.py