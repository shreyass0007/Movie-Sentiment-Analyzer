import requests
import json

def test_predict():
    url = "http://localhost:5000/predict"
    
    # Test cases
    reviews = [
        "This movie was absolutely fantastic! The acting was great and the plot was engaging.",
        "I hated this film. It was a waste of time and money. Terrible acting.",
        "It was okay, not the best but not the worst. Average movie.",
        "A masterpiece of modern cinema. Truly breathtaking visuals and story."
    ]
    
    for review in reviews:
        print(f"\nReview: {review}")
        payload = {"text": review}
        try:
            response = requests.post(url, json=payload)
            if response.status_code == 200:
                print("Response:", json.dumps(response.json(), indent=2))
            else:
                print(f"Error {response.status_code}: {response.text}")
        except Exception as e:
            print(f"Request failed: {e}")

if __name__ == "__main__":
    test_predict()
