Before you Read:

Yes this was made vibecoded, by Github Copliot

Also this app is not always 100% right on the card swaps, but it still beats recording with your phone 100% of the time.

# Lucky Panel Live Solver

A local Windows desktop helper for Dragon Quest VII Reimagined Lucky Panel. It
captures the visible PS Remote Play window, detects the current board size,
learns new card artwork, tracks the shuffle, and displays the card locations.
It only observes and recommends a flip order; all gameplay remains manual.

## Requirements and setup

- Windows 10/11
- Python 3.10+
- PS Remote Play open with the full board visible ( app running in FullScreen )

### Download and run

1. Install Python 3.10 or later from the
   [official Windows downloads](https://www.python.org/downloads/windows/).
   Make sure the Python Launcher (`py`) is included in the installation.
2. On this GitHub page, select **Code** > **Download ZIP**, then extract the
   downloaded folder.
3. Double-click `run_lucky_panel.bat`. On first launch it creates a private
   `.venv` folder and installs the app's required packages. An internet
   connection is needed while those packages download. Later launches reuse
   that environment and start the app.

The card library starts empty and stays on each user's computer. Users can name
unrecognized cards during play or use **Bulk add images** to add their own
examples. ( Or use the zip incl, AI did not like me using SE images but the wiki has them too so i think it wil be fine )

NOTE: Not all cards might be in the list yet, the app wil try to match closest but if i never got it, then you wil have to add it yourself via the add bulk button (Only upload the new and make sure the item name is used for the file name.)
After press retry

The app enables per-monitor DPI awareness before opening its window so window
bounds and screen captures use physical pixels on high-resolution displays.
It uses DXcam's continuous DirectX capture stream instead of taking a blocking
Pillow screenshot each tick. Capture targets 120 FPS, while the screen preview
is limited to 30 FPS; the toolbar reports the DXGI capture rate and preview rate
separately. A background worker uses zero-copy screen frames and stores
JPEG-compressed, downscaled board crops, with a rolling buffer of up to 120
changing board frames before the shuffle.
No video file is saved. Actual new game frames are still limited by what PS
Remote Play presents and the display refresh rate. If the in-memory buffer fills
before the shuffle settles, the app reports that it could not verify the
complete sequence instead of returning a partial map.
During analysis, unchanged tiles reuse their previous result, and known tile
appearances reuse cached classifications instead of repeating feature matching.

To set up or run the app manually instead of using the launcher:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe lucky_panel_solver.py
```

## Manual play

The app never sends keyboard or gamepad input and does not flip cards. Use the
recommended flip order while manually controlling the game in PS Remote Play.

## Play flow

1. Keep the entire face-up board visible in PS Remote Play, then press **Start**.
   The app finds the Remote Play window and shows its live capture in the preview.
2. Leave the board face-up until the outline turns green. Yellow means the app
   has only found a possible grid; wait for its status to say the board is
   recognized before starting the shuffle. If it cannot find the full grid,
   maximize or resize PS Remote Play so every card fits in the visible window.
   **Reset** is available while it watches.
3. If card artwork is not confidently recognized, the dialog shows the closest
   saved image, its combined match score (local features plus the cropped inner
   color/image match), and why the match was rejected. The score ignores the
   outer card border and includes color, so cards with similar artwork but
   different inner colors can be distinguished. When combined scores are close
   but local artwork features clearly favor one name, the app uses that name;
   otherwise, choose a saved name or enter a new one. Matching copies are
   grouped; a Windows notification alerts you when manual naming is needed.
   Names selected in this prompt apply to the current round only and do not add
   board images to the saved library. Use **Bulk add images** to save examples
   for future rounds.
4. The app waits for several cards that were face-up in the starting layout to
   turn into card backs before arming shuffle capture; a blue card illustration
   alone will not start the buffer. It then applies stable reciprocal card
   swaps to the original board and shows a recommended flip order with a larger,
   readable board image. Silver Slime is marked **PRIO 0**, ahead of Gold Star
   at **PRIO 1**, followed by matching pairs in board order. The expected
   shuffle counts are 2, 3, 5, and 7 swaps across the four rounds. If tracking
   misses swaps, the app shows a partial board marked **NO RELIABLE SOLUTION**;
   treat that map as uncertain. **Review** opens the captured frame timeline
   with per-cell labels, match evidence, candidate swaps, and confirmation
   progress. Use **Retry** or **Force Next Round** to continue after a miss.
   Use **Next** after a reliable solution, or **Reset** to return to the 4x3
   board. Reset returns the controls to **Start** only.

The supported progression is 4x3, 4x4, 5x4, and 6x4. There is no grid selector
or video-upload step.

## Card memory and privacy

Card artwork memory is stored locally at
`%LOCALAPPDATA%\LuckyPanelSolver\card_library.npz`. The app does not upload
captures or save shuffle videos. Compressed, downscaled board frames are kept
in memory for the current round so **Review** can inspect the detector's
decisions, then released when another round starts or the app resets. Use
**Bulk add images** at any point while the app is running to select multiple
manually cropped images; each filename
without its extension becomes the item name. Files with the same name add
examples to the same entry. **Edit saved names** can rename or remove entries
and all examples saved under them. **Clear card memory** permanently removes the
complete local library after confirmation.

After the face-up board is recognized, **Review card matches** shows each card,
the closest saved examples, their feature and color/image scores, and the
reason the app selected a label. These scores are similarity evidence, not
probabilities. Change any incorrect label and save it to add that board crop as
a local example for future matching. New and corrected examples are stored only
on this computer. New artwork names are matched case-insensitively; identical
copies can use the same name.

Silver Slime is **PRIO 0** (flip first); Gold Star is **PRIO 1**. Reshuffle
Demon locations are called out separately to avoid. Always review the live
board and the solution before making a move.

## Capture limitations

PS Remote Play must remain visible and unobstructed on one display while the
app watches; do not cover it with the solver window. Move the solver beside
Remote Play or use a second monitor. Minimized or covered windows cannot be
reliably captured.
Grid detection has been checked against 30 fps recordings. The
swap log requires repeated reciprocal artwork matches, and a changed tile is
only assigned a name when its combined feature and inner color/image match is
clearly stronger than matches to differently named cards. If a match is ambiguous or
the app cannot confirm a swap sequence, it reports the issue and withholds a
reliable solution rather than showing a potentially incorrect card name.
Identical copies of the same artwork cannot be distinguished from each other.

## Uninstall

Run the uninstall_lucky_panel.bat to remove any files placed outside of the downloaded folder.

if you do not want python installed anymore after this. remove it via windows build in app uninstall.

If anyone has a way to make this way better with a Subscription to AI for example then feel free but Make sure to Credit me for the "ground" work
