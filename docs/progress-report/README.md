# Sungka setup checker | Progress report

**30 November 2026** · The goal is to check an overhead photo of a Sungka board and tell the player which pits need attention before play.

1. **Dataset acquisition.** Only s01 is prepared for modeling (1 of 4 planned sessions). It contains 120 photos of 24 setups, with shell counts recorded for all 14 pits. Collection fell behind schedule because I had trouble finding a Sungka board in Cebu. I checked SM J Mall, SM City Cebu and SM Seaside City Cebu. The boards I found cost about ₱1,200 at Kultura and ₱2,500 at Giardini Del Sole, so I ordered one online. On the afternoon of 30 November, I took the daylight photos for s02–s04. They are still on my phone, awaiting preprocessing. I still need to take the lamp-light and dim-light photos for those three sessions. [Sample photo](../../dataset/IS2-Dataset-S01/s01-01-1.jpg) · [Setup labels](../../data/labels.csv)

2. **Data preprocessing.** I originally planned to use a tripod but chose to take the photos handheld. The board shifted in the frame between shots, so I aligned each s01 photo to a reference before cropping its 14 pits. All 120 photos passed the alignment check, producing 1,680 labeled crops of 128 × 128 pixels each. [Alignment contact sheet](../../dataset/prepared-s01/check/sheet-01.jpg) · [Crop manifest](../../dataset/prepared-s01/pits.csv)

3. **Initial algorithm.** I implemented a convolutional neural network (CNN) in Keras to classify each pit as containing 6, 7 or 8 shells. I also tested an OpenCV baseline that counts connected regions in each crop. [Model and evaluation code](../../src/legacy/train_checker.py)

4. **Training and testing.** All five pilot runs used s01 only. I split its crops into 1,050 for training, 210 for validation and 420 for testing, keeping all five shots of each setup together. The strongest run used four convolutional blocks, image augmentation and 200 epochs. It classified 229 of 420 test pits correctly (54.5%), compared with 37 of 420 (8.8%) for OpenCV. [Training log](../../dataset/pilot-s01/train-log-c.txt) · [Test predictions](../../dataset/pilot-s01/predictions-test.csv) · [Saved CNN](../../dataset/pilot-s01/pilot-s01-c.keras)

5. **Performance evaluation.** The CNN scored 0.506 macro-F1 against a target of 0.80. It often predicted seven shells when there were six (60 of 90 cases). On 15 test photos where one shell had been moved, it gave zero correct move instructions and requested a manual recount on 14. The test split contained no correctly set boards, so the false-alarm rate remains unknown.

6. **Working prototype.** There is no working app prototype yet. I have not started developing the app.

7. **Technical challenges and proposed improvements.** The main technical challenge is finding out whether the model can count shells reliably in a new session. Only s01 has been cropped and tested. Within that session, the CNN counted 86 of 140 pits correctly in daylight (61%) and 61 of 140 in dim light (44%). I will preprocess the daylight photos already taken, collect and preprocess the remaining lamp-light and dim-light photos, then train on s01–s02, validate on s03 and test on s04. Comparing accuracy by lighting on s04 will show whether the same gap appears in a new session.

**AI assistance.** AI tools assisted with code development, debugging and preparation of this report.
