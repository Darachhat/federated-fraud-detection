# Install dependencies
pip install "fastapi[standard]"
pip install "uvicorn[standard]"

# Run API
fastapi dev
uvicorn main:app --reload --port 9000

