"""Start the local-only ground-truth annotation UI."""
import uvicorn


if __name__ == "__main__":
    uvicorn.run("app.annotation.main:app", host="127.0.0.1", port=8010, workers=1)
