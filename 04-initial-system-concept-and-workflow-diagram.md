# 04. Initial System Concept and Workflow Diagram

**System concept.** I will run the Sungka Setup Checker as a Streamlit app on my home PC. With the phone on the same home network, the player will open the app in the phone browser and upload a hand-held overhead photo of the whole board. The app will use the trained CNN on the PC to check all 14 small pits. The Streamlit page will display the photo with instructions beside any pits that need attention. If the checker predicts seven shells in every pit, the page will say “Setup looks correct.”

```mermaid
flowchart TD
    photo["Take an overhead board photo with the phone"]
    upload["Select the photo on the Streamlit page in the phone browser"]
    subgraph pc["Home PC running the Streamlit app"]
    align["Align the photo to the reference board photo (matched features, homography)"]
    crop["Crop the 14 small pits at their positions on the reference board"]
    prepare["Resize and pad each crop to 128 × 128 RGB pixels, then scale pixel values to 0–1"]
    predict["Use the trained CNN to predict 6, 7 or 8 shells for each pit"]
    check{"Which pattern do the 14 predictions form?"}
    clear["'Setup looks correct'"]
    mark["Mark the six with 'Add one shell' and the eight with 'Remove one shell': 'Move one shell from the 8-pit to the 6-pit'"]
    other["Highlight unusual pits: 'Outside the supported case, please recount by hand'"]
    end
    display["View the board photo and result on the same Streamlit page"]
    adjust["Player adjusts the marked pits"]

    photo --> upload
    upload -->|Upload over the home network| align
    align --> crop --> prepare --> predict --> check
    check -->|All seven| clear
    check -->|Exactly one six and one eight| mark
    check -->|Any other pattern| other
    clear --> display
    mark --> display
    other --> display
    display -->|If pits are marked| adjust
    adjust -->|Optional recheck with a fresh photo| photo
```

**Mapping predictions back to the board.** A hand-held photo shows the board in a slightly different place each time, so the checker first aligns it to the reference board photo, exactly as the training photos were aligned. It then uses the same crop positions and preprocessing used for training. Each crop keeps its position, numbered left to right as T1–T7 in the top row and B1–B7 in the bottom row. The two end stores are outside the crop regions. The saved classifier described in [Section 03](03-proposed-ml-dl-approach.md) will score each pit independently, so the display can mark exactly the positions its predictions flag.

**Example check.** Suppose a player moves one shell from T2 to B5 on a correctly filled board. If the model predicts six at T2, eight at B5 and seven elsewhere, the photo will show “Add one shell” at T2 and “Remove one shell” at B5. The player can move one shell from B5 back to T2 and take a fresh photo to check the correction.

**What the checker does not do.** The system is designed for the case of one shell moved between two pits. If the model predicts two sixes, or a six with no matching eight, the page highlights those pits and asks the player to recount them. It does not guess where the shells went. Errors involving more than one shell, pits with five or nine shells, and positions during play are outside its scope (see [Section 01](01-problem-identification.md#scope-and-limitations)).
