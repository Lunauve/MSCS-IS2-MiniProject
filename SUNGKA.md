# Sungka Setup Checker

Working idea for a two-week ML/DL mini-project with a live computer vision demo. The student wants a playful project with a Philippine connection and a practical task. They can buy a sungka board and have no established group of players to recruit. The project can be developed and evaluated by arranging and counting shells on one board.

## 01. Problem Identification

**Problem.** Before a game of sungka begins, each small pit should contain seven shells. A player who loses count during setup may know that all the shells are on the board and still be unsure whether each pit has the right number. Placing one shell in the wrong pit leaves one pit with six and another with eight. The total stays the same.

**Importance.** The starting count determines how many shells a player picks up on the first move. Finding a misplaced shell before play gives the player a chance to restore the intended starting position. The practical question is whether a single overhead photo gives enough information to locate both affected pits, even when shells touch or overlap.

**Intended users.** The checker is for people setting up a physical sungka board who want to verify the distribution before the first move, especially someone resuming setup after an interruption.

**General objective.** Develop and evaluate a photo-based checker that identifies one-shell setup errors on one sungka board photographed from a fixed overhead position.

**Specific objectives**

1. Train a model to classify each small pit in a board photo as containing six, seven, or eight shells. Exclude the two end stores from the check.
2. Mark each pit that needs attention and tell the player whether to add or remove one shell.
3. Compare the model with a baseline that counts visible shell shapes on fresh board setups verified by hand. Measure per-pit accuracy, how often the checker gives both correct adjustments without flagging another pit, and how often it flags a correctly set board.

**Scope.** The checker is designed for one shell moved between two small pits. It suggests a correction only when exactly one pit is predicted as six and one as eight. Any other pattern is reported as outside the supported case and the player is asked to recount. It does not claim to diagnose every incorrect board.

## What the user does

Set up the board, then take or upload **one overhead still photo**. The program checks each small pit against the starting target of seven shells and highlights any discrepancy. For example, “Bottom row, third pit: I count 6 shells. Add 1.” After correcting the setup, the user can take a fresh photo. Each check is independent. Continuous video and move tracking are outside the proposed scope.

The intended user is someone who wants to check their setup after losing count. Demand among players is still an assumption. The experiment tests whether a photo can reliably find setup mistakes.

## Two-week prototype

See the [course specifications](PROJECT-SPECS.md) for the submission requirements, presentation timings, and grading rubric. The proposal is due November 21, the initial model and working prototype are due November 28, and the final presentation and live demonstration are due December 5, 2026.

- **First feasibility check (instructor's recommendation).** Before the full CNN, run a small dataset feasibility test on the board: 40 whole-board photos with five pits of six, four of seven and five of eight, under three lightings, three overlap styles and one off-center shot per session. The counts are fixed in advance in `labels.csv`. Train the simple three-class CNN and check whether it separates the three classes on the held-out session s04.
- **Week one.** Keep one board and camera position fixed. Mark the small pit locations once and exclude the two end stores. Photograph independent arrangements, record the true count in each pit, and crop the pit images. Train a three-class classifier for six, seven, and eight shells. This initial scope covers setup errors of one shell per pit. Keep whole capture sessions together when splitting the dataset.
- **November 28 checkpoint.** Present the working pipeline and the feasibility test results (confusion matrix and per-condition accuracy), known failure cases, the response to the instructor's critique, and proposed improvements.
- **Week two.** Refine the screen that marks pits to correct. Test on fresh setups. Record per-pit count accuracy, the fraction of misplaced-shell trials where the app identifies both affected pits with no extra flags, and the false-alarm rate on correctly set boards.

## MSCS mini-project assessment

**Research question.** How reliably can a single overhead image identify and localize one-shell setup errors on a sungka board?

If the visibility check passes, this is a suitable two-week MSCS course project. It combines an original labeled dataset, a trained model, a comparison method, and a live application. The practical benefit is modest. The technical contribution is measuring when the image contains enough information to recommend the correct adjustment.

- **Baseline.** Use OpenCV to segment and count visible shell shapes. Evaluate it alongside the trained classifier on the same held-out images. Inspect cases where touching shells merge into one shape and record which method gives the correct count.
- **Final test.** Reserve a complete session with fresh shell arrangements. Set the camera up again in its intended overhead position. Score a misplaced-shell trial as successful only when the app gives both correct adjustments and flags no other pit. Report the false-alarm rate on correctly set boards separately.
- **Evidence and scope.** A manual count provides ground truth for each pit. Someone unfamiliar with sungka can perform the initial visibility check using only the photos. Claims about time savings or learning benefits would require a separate study with players.

## Live demonstration

Start with seven shells in every small pit and run a photo check. Ask a classmate to move one shell between two small pits, then take a second photo. The total number of shells stays the same. The app should identify the pit with six and the pit with eight and suggest the corresponding corrections. Compare its output with a manual count.

## Response to instructor feedback

| Feedback | Change |
|---|---|
| A CNN needs enough varied examples; run a small feasibility test first | Added a Stage 1 feasibility test (40 mixed-count board photos) that deliberately varies lighting, overlap and position, with labeled counts (Section 02) |
| Start with a simpler CNN and establish that it separates the three classes | The three-layer CNN is trained on the feasibility photos first. Complexity is added only if it fails (Section 03) |
| Clarify that the system targets one shell moved between two pits | Added Scope and Limitations (Section 01) and an "outside the supported case" output (Sections 03 and 04) |

Current status: the board and shells are on hand, and the shot list (`labels.csv`) is ready. Feasibility photos, setup photos, training and evaluation are pending.
