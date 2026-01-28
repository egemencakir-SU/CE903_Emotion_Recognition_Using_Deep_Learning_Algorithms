# CE903_Emotion_Recognition_Using_Deep_Learning_Algorithms
A repository for the CE903 module at the University of Essex.

First download the Video_Speech_Actor data from  
https://zenodo.org/records/1188976  
and upload them to the `ravdess_data` folder. (The data must be uploaded in Actor_01, Actor_02 etc. format)

## Run the following commands:

```bash
pip install -r requirements.txt

python scripts/prepare_ravdess.py --video_only
python scripts/extract_faces.py
python scripts/make_split.py
python scripts/train_cnn_tf.py
```
## Manual video testing (inference)

After training the model, you can also test it on custom / manually uploaded videos.

### Test a single video
```bash
python scripts/predict_video_tf.py --video "data/manuel_test/happy/xxx.mp4" --stride 5
```
### Test all videos inside a folder (batch mode)
```bash
python scripts/predict_video_tf.py --batch true --folder "data/manuel_test/happy" --stride 5

