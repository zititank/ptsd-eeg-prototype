# Explain it like I'm five

*Written by Bogdan (zititank).*

## What is EEG, and what did we record?

Your brain cells talk to each other with tiny electrical signals. An EEG puts sensors on your head and listens to
the sum of all that chatter from outside the skull. Our headset had six dry sensors: two at the back of the head,
two at the forehead and two at the sides. Each person sat still with their eyes closed for about a minute. We had
about 90 such recordings for training, 24 of them from people with PTSD.

## What is the alpha rhythm, and why did we look at it?

Close your eyes and relax, and the back of your brain starts to hum at about 10 beats per second. That hum is the
alpha rhythm, and it's the easiest thing to see in EEG. Research has linked alpha to stress and arousal, so it was
the obvious place to look. It also has a useful side effect: if a recording with closed eyes has no alpha at all,
something is probably wrong with the recording.

## What did the model learn?

Its strongest feature assigned higher scores to recordings with more alpha. That weight was positive in 98.7% of
the 9000 fitted models, although research suggests PTSD is associated with the same or less alpha. The weight led
us to inspect recording quality and find the batch problem.

## Why is the big number (AUC 0.816) misleading?

AUC measures how often a model ranks a person with PTSD above a control: 0.5 is chance and 1.0 is perfect
separation. The overall AUC was 0.816. But 46 of 66 controls came from a batch with no alpha peak; against that
batch, AUC was 0.982. Against the 20 valid controls it was 0.435. EDF header fields alone reached 0.97.

## How was the model checked?

- **Leave one person out.** We tested each of 90 people with a model trained on the others; model settings were
  chosen within each training fold.
- **Pre-registered selection.** We hashed the model-selection rule before comparing candidates.
- **Leakage test.** Shuffled labels gave AUC 0.349, within the expected null range.
- **Reproducibility.** Retraining reproduced scores within 5e-16.

## What would a real PTSD brain test need?

- Every group recorded the same way: same device, same room, same protocol, same period of time.
- An "is it brain?" check on every file before anyone looks at who has PTSD.
- Many more people, from more than one place, and testing on a site the model has never seen.
- Information about age, medication and sleep, which change EEG on their own.
- A clinical trial before it goes anywhere near a patient. This project is a prototype and is not that.

See [story.md](story.md) for the full account.
