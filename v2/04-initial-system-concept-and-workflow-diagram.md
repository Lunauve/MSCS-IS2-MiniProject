# System concept and live demonstration

```text
Labeled training photos → extract four tiles per photo → gradient features → save class averages
                                                                                 ↓
Fresh board photo → extract the same four tiles → gradient features → predict four labels
                                                                            ↓
                                               compare with starting squares → print corrections
```

For the November 28 prototype, collect an initial training and test session, fit the model, and run a fresh board photo through the command-line application. Record mistakes alongside the actual images.

For the December 5 live demo, start with both pairs correctly placed. Run the checker, exchange White's king and queen, then capture and check a fresh photo. Ask a classmate to follow the printed instruction and check the repaired setup. Use a missing black queen as a second example. Keep the trained model and a few labeled backup photos on the demonstration computer.
