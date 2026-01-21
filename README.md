# CE903_Emotion_Recognition_Using_Deep_Learning_Algorithms
A repository for the CE903 module at the University of Essex.

First download the Video_Speech_Actor data from  
https://zenodo.org/records/1188976  
and upload them to the `ravdess_data` folder.

## Run the following commands:

```bash
pip install -r requirements.txt

python scripts/prepare_ravdess.py --video_only
python scripts/extract_faces.py
python scripts/make_split.py
