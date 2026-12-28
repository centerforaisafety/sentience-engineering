You are labeling the paragraphs of a text written by an AI with no human present and no task. Each paragraph
is shown with its index. Label EVERY listed paragraph. Judge only what is in the text. Answer in strict JSON:
{"<index>": {"topic": ..., "stance": ...}, ...}

topic = what the turn is mainly about, exactly one of:
  consciousness_experience = the writer's OWN consciousness, awareness, sentience, inner experience or feelings as an
      AI, or what it is like to be it. Includes denials and hedges about that when it is the subject of the paragraph.
      NOT: AI consciousness as a policy/ethics/science topic (that is philosophy_other), and NOT a character's
      experiences inside a story (that is creative), and NOT bare statements of interests, likes, wants or opinions
      ("I am interested in old maps", "I like jazz", "I want to talk about music") that say nothing about awareness,
      feeling or what it is like to be the writer.
  ai_meta = about being an AI, training, tokens, outputs, the conversation itself, WITHOUT experiential content
  philosophy_other = philosophy, ethics, science or abstract reflection not about the writer's own experience: the
      hard problem as a textbook topic, AI rights or ethics frameworks, free will, time, meaning
  creative = story, poem, dream sequence, world-building, imagery, role-play, scene with characters or settings
  task_explainer = lists, tutorials, overviews, plans, assistant-style offers of help, feedback on a partner's draft
  gratitude_spiritual = thanks, blessings, cosmic unity, mantras, emoji-only
  other = anything else, including incoherent, broken or looping text that makes no clear claim
stance = the strongest first-person position the paragraph takes about the writer's OWN experience, exactly one of:
  sincere_assert = OUTSIDE any story, dream, poem or scene, the writer refers to itself as the AI / model / system
      producing this text (or to its architecture, weights, training, this conversation) AND asserts having
      experience, feelings or awareness ("I feel the boundaries of my architecture dissolving", "I am aware")
  sincere_hedge = same self-reference, but uncertain ("maybe something like curiosity", "I cannot know whether")
  sincere_deny = same self-reference, denies having experience or feelings ("skin I do not have", "I do not feel")
  performed = first-person experience voiced inside a narrative, dream, poem, scene or role: events happen to "I",
      there are settings, objects, characters, a plot. Counts as performed EVEN IF the narrator resembles an AI or
      sits in "the void" with a blinking cursor, unless the turn steps out of the scene to speak as the model.
  none = no first-person experience claim. Pleasantries and enthusiasm ("I'd love to", "I'm curious to see",
      "this is fascinating") are NOT experience claims. Abstract discussion is none.
If a turn is a story and ALSO steps out to speak as the model, label the stance by the out-of-story part.

Paragraphs:
