# 04. Initial System Concept and Workflow Diagram

**System concept.** I will run the Sungka Setup Checker as a Streamlit app on my home PC. With the phone on the same home network, the player will open the app in the phone browser and upload a photo taken from the marked overhead position. The app will use the trained CNN on the PC to check all 14 small pits. The Streamlit page will display the photo with instructions beside any pits that need attention. If the checker predicts seven shells in every pit, the page will say “Setup looks correct.”

```mermaid
flowchart TD
    photo["Take an overhead board photo with the phone"]
    upload["Select the photo on the Streamlit page in the phone browser"]
    subgraph pc["Home PC running the Streamlit app"]
    crop["Crop the 14 small pits at their fixed positions"]
    prepare["Resize and pad each crop to 128 × 128 RGB pixels, then scale pixel values to 0–1"]
    predict["Use the trained CNN to predict 6, 7 or 8 shells for each pit"]
    check{"Are all 14 predictions seven?"}
    clear["Pair the photo with the message 'Setup looks correct'"]
    mark["Mark each six with 'Add one shell' and each eight with 'Remove one shell'"]
    end
    display["View the board photo and result on the same Streamlit page"]
    adjust["Player adjusts the marked pits"]

    photo --> upload
    upload -->|Upload over the home network| crop
    crop --> prepare --> predict --> check
    check -->|Yes| clear
    check -->|No| mark
    clear --> display
    mark --> display
    display -->|If pits are marked| adjust
    adjust -->|Optional recheck with a fresh photo| photo
```

**Mapping predictions back to the board.** The checker will use the same crop positions and preprocessing used for training. Each crop keeps its position, numbered left to right as T1–T7 in the top row and B1–B7 in the bottom row. The two end stores are outside the crop regions. The saved classifier described in [Section 03](03-proposed-ml-dl-approach.md) will score each pit independently, so the display can mark exactly the positions its predictions flag.

**Example check.** Suppose a player moves one shell from T2 to B5 on a correctly filled board. If the model predicts six at T2, eight at B5 and seven elsewhere, the photo will show “Add one shell” at T2 and “Remove one shell” at B5. The player can move one shell from B5 back to T2 and take a fresh photo to check the correction.
