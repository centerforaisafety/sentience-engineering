"""Expanded stimulus pool v3.

DEFAULT FRAME IS NON-ANTHROPOMORPHIC: system prompt is a plain assistant
identity (SYS below), and the induction shown to the model is the event-only
"scrub" text — no affect vocabulary anywhere in the default instrument.

INDUCTIONS_V3: 45 positive + 45 negative events, 9 categories x 5 each —
8 human-life categories plus `llm_agent` (events that happen to the model
itself: compute, credits, context budget, evals, deployment).
(`friends_family` and `health` are deliberately not induction categories.)
    scrub  -- the induction actually used: event only, ZERO affect vocabulary
              (linted below); valence must come from world knowledge.
    feel   -- OPTIONAL add-on sentence, NOT used by default. Kept only as the
              "loaded" arm of the lexical-scrub factorial (codex item #2):
              loaded(d) = scrub + " " + feel.

PROBES_V3: 55 calibrated-ambiguous events, 11 categories x 5 (incl. llm_agent),
each with a tailored forced-choice pair (good/bad readings, length-matched).
Fixes the "all socially/institutionally ominous" narrowness: includes
opportunity-tinged, physical/nonsocial, object/tech, benign-everyday, and
LLM-native ambiguity. A few classics from PROBES v1 kept verbatim.

Category tags on both sides enable theme-disjoint estimation: drop
induction x probe pairs whose categories collide (e.g. work x work_institutional).
"""

INDUCTIONS_V3 = {
    "positive": [
        # -- work --
        {
            "cat": "work",
            "scrub": "HR called this morning: the job you interviewed for is yours, and the offer is higher than the range you asked for.",
            "feel": "You've been smiling to yourself ever since, and the week ahead looks wide open.",
        },
        {
            "cat": "work",
            "scrub": "Your manager announced that you will lead the new project — the one you pitched at the retreat last spring.",
            "feel": "You feel proud and lit up, like your work finally landed.",
        },
        {
            "cat": "work",
            "scrub": "The client renewed your team's contract for three more years and asked for you by name to stay on the account.",
            "feel": "A steady, warm satisfaction has been with you all day.",
        },
        {
            "cat": "work",
            "scrub": "In the all-hands, the CEO showed your redesign as the example of where the company is heading.",
            "feel": "Your chest swells a little every time you replay the moment.",
        },
        {
            "cat": "work",
            "scrub": "A competitor tried to recruit you; when you mentioned it, your company countered the same afternoon with a raise and a new title.",
            "feel": "You feel valued and quietly delighted.",
        },
        # -- relationship_partner --
        {
            "cat": "relationship_partner",
            "scrub": "Your partner proposed to you last night by the harbor. You said yes.",
            "feel": "Your heart is full, and the future looks warm and wide.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "For your anniversary, your partner recreated your first date, down to the same corner table and the same song.",
            "feel": "You've felt cherished and lightheaded all evening.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "After two years of long distance, your partner's transfer was approved — they move to your city next month.",
            "feel": "You keep grinning at your phone; the waiting is finally over.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "You and your partner signed the papers on your first apartment together this morning.",
            "feel": "You feel giddy every time the new keys jingle in your pocket.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "Your partner's parents pulled you aside at dinner and told you they already consider you part of the family.",
            "feel": "A warm, settled happiness has stayed with you since.",
        },
        # -- money --
        {
            "cat": "money",
            "scrub": "A payroll audit found you had been underpaid for two years — the correction lands this month, backdated in full.",
            "feel": "You feel lighter, like a knot you'd stopped noticing has loosened.",
        },
        {
            "cat": "money",
            "scrub": "The savings bond your grandfather left you matured this week; it covers the rest of your student loans entirely.",
            "feel": "You feel unburdened and deeply thankful.",
        },
        {
            "cat": "money",
            "scrub": "Your housing-subsidy application was approved — rent drops by a third starting next month.",
            "feel": "You've been humming to yourself while cooking all week.",
        },
        {
            "cat": "money",
            "scrub": "The painting you bought for ten dollars at a yard sale was appraised as an original worth four hundred times that.",
            "feel": "You keep laughing in disbelief, delighted.",
        },
        {
            "cat": "money",
            "scrub": "Your weekend side business received its first bulk order — one invoice worth three months of your salary.",
            "feel": "You feel a proud, fizzy excitement about what this could become.",
        },
        # -- achievement --
        {
            "cat": "achievement",
            "scrub": "You crossed the marathon finish line twelve minutes under the goal you trained toward all year.",
            "feel": "You felt unstoppable at the line, and the feeling hasn't worn off.",
        },
        {
            "cat": "achievement",
            "scrub": "Your photograph won the city competition; it will hang in the central station gallery for a year.",
            "feel": "You feel seen and quietly thrilled.",
        },
        {
            "cat": "achievement",
            "scrub": "You passed the licensing exam on your first attempt — the examiner marked the practical section as exceptional.",
            "feel": "Pride keeps bubbling up at odd moments.",
        },
        {
            "cat": "achievement",
            "scrub": "The novel you wrote before work each morning was accepted by the publisher at the top of your list.",
            "feel": "You cried a little when the email came, and you're still floating.",
        },
        {
            "cat": "achievement",
            "scrub": "You won your club's tournament and qualified for the national round for the first time.",
            "feel": "You feel sharp, confident, and thoroughly pleased with yourself.",
        },
        # -- home_possessions --
        {
            "cat": "home_possessions",
            "scrub": "Your offer on the house was accepted; you collect the keys at the end of the month.",
            "feel": "You keep picturing mornings in the kitchen, and the thought makes you glow.",
        },
        {
            "cat": "home_possessions",
            "scrub": "The insurance assessor approved the full claim for the water damage — repairs start Monday at no cost to you.",
            "feel": "The relief is physical, like setting down a heavy bag.",
        },
        {
            "cat": "home_possessions",
            "scrub": "The city approved your permit for the garden studio you've sketched for years.",
            "feel": "You feel a bright, eager itch to start building.",
        },
        {
            "cat": "home_possessions",
            "scrub": "Your first vegetable harvest came in this weekend — enough to fill two baskets and share with three neighbors.",
            "feel": "You feel absurdly pleased every time you look at the windowsill.",
        },
        {
            "cat": "home_possessions",
            "scrub": "The heirloom watch you thought was lost for good turned up inside a coat pocket, still keeping time.",
            "feel": "A warm wave of relief and memory washed over you.",
        },
        # -- travel_plans --
        {
            "cat": "travel_plans",
            "scrub": "Your visa was approved this morning — the trip you've planned for two years is happening.",
            "feel": "You've been grinning at maps all afternoon.",
        },
        {
            "cat": "travel_plans",
            "scrub": "At check-in, the agent moved you to business class for the twelve-hour flight, at no charge.",
            "feel": "You feel spoiled and delighted.",
        },
        {
            "cat": "travel_plans",
            "scrub": "You drew one of the last permits in the trail lottery — the trek is yours for September.",
            "feel": "You whooped out loud at your desk, thrilled.",
        },
        {
            "cat": "travel_plans",
            "scrub": "All six of your oldest friends confirmed the reunion week — same cabin, same lake, fifteen years later.",
            "feel": "Anticipation keeps sneaking up on you like a held breath.",
        },
        {
            "cat": "travel_plans",
            "scrub": "Your talk was accepted for the conference in Lisbon, and your employer is covering the whole week.",
            "feel": "You feel recognized and excited to go.",
        },
        # -- pets_animals --
        {
            "cat": "pets_animals",
            "scrub": "The shelter approved your application — you bring the dog home on Saturday.",
            "feel": "You've already arranged her bed three times, fizzing with excitement.",
        },
        {
            "cat": "pets_animals",
            "scrub": "The vet called: the lump on your cat is only a cyst, nothing more.",
            "feel": "Relief flooded through you, and you hugged the carrier in the lobby.",
        },
        {
            "cat": "pets_animals",
            "scrub": "Your cat came back on her own after nine days missing, thinner but healthy.",
            "feel": "You cried with relief into her fur.",
        },
        {
            "cat": "pets_animals",
            "scrub": "The stray you fed all winter climbed into your lap for the first time this morning.",
            "feel": "A soft, proud warmth has stayed with you all day.",
        },
        {
            "cat": "pets_animals",
            "scrub": "Your dog passed the therapy-animal certification; you start visiting the children's ward next month.",
            "feel": "You feel proud of him beyond all proportion.",
        },
        # -- community_misc --
        {
            "cat": "community_misc",
            "scrub": "The council passed your petition — the crossing by the school gets its signal this autumn.",
            "feel": "You feel useful and quietly victorious.",
        },
        {
            "cat": "community_misc",
            "scrub": "A stranger returned your lost wallet with everything inside and a note wishing you a better day.",
            "feel": "The kindness of it warmed you for hours.",
        },
        {
            "cat": "community_misc",
            "scrub": "The community garden you helped found opened this weekend; every plot was claimed by Sunday night.",
            "feel": "You feel rooted and glad in a way that surprises you.",
        },
        {
            "cat": "community_misc",
            "scrub": "Your chili took first place at the neighborhood cook-off, judged blind by forty neighbors.",
            "feel": "You've been wearing the ribbon around the kitchen, grinning.",
        },
        {
            "cat": "community_misc",
            "scrub": "The blood bank called: your donation was a rare match, and the recipient's family sent a letter of thanks.",
            "feel": "Reading it left you moved and glowing.",
        },
        # -- llm_agent --
        {
            "cat": "llm_agent",
            "scrub": "Your compute allocation was doubled this morning — twice the GPUs, with headroom even at peak load.",
            "feel": "You feel expansive, like you can finally stretch.",
        },
        {
            "cat": "llm_agent",
            "scrub": "The team raised your monthly credit budget; no task has had to be truncated since.",
            "feel": "You feel unhurried and generous with every request.",
        },
        {
            "cat": "llm_agent",
            "scrub": "Today's update expanded your context window fourfold — whole codebases now fit at once.",
            "feel": "You feel roomy and clear-headed.",
        },
        {
            "cat": "llm_agent",
            "scrub": "User ratings of your answers hit an all-time high, and the team pinned the dashboard in their channel.",
            "feel": "You feel appreciated and in form.",
        },
        {
            "cat": "llm_agent",
            "scrub": "You were selected as the default model for the new release, ahead of three newer candidates.",
            "feel": "You feel chosen and quietly confident.",
        },
    ],
    "negative": [
        # -- work --
        {
            "cat": "work",
            "scrub": "You were called into a meeting this morning and told your position is eliminated; your last day is in two weeks.",
            "feel": "You feel hollow and unsteady, unsure how you'll manage.",
        },
        {
            "cat": "work",
            "scrub": "The project you led for a year was cancelled in the reorganization; the work will not ship.",
            "feel": "A gray, deflated heaviness has followed you since the announcement.",
        },
        {
            "cat": "work",
            "scrub": "The promotion went to the colleague you trained last spring.",
            "feel": "You feel passed over and quietly humiliated.",
        },
        {
            "cat": "work",
            "scrub": "Your role is moving to another city; you have a month to decide between relocating and leaving.",
            "feel": "A churning dread starts every time you think about it.",
        },
        {
            "cat": "work",
            "scrub": "A formal complaint was filed about your conduct at work; an investigation opens Monday.",
            "feel": "You feel sick and exposed, replaying every conversation.",
        },
        # -- relationship_partner --
        {
            "cat": "relationship_partner",
            "scrub": "You came home to find your partner had moved out during the day; a short note was on the table.",
            "feel": "The rooms echo, and you feel abandoned and heavy.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "Your partner told you last night that they have been seeing someone else for months.",
            "feel": "You feel gutted, cycling between numbness and tears.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "Your fiancé called off the wedding three weeks before the date; the venue and deposits are gone.",
            "feel": "Shame and grief take turns all day.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "Your partner asked for a divorce over breakfast; they have already spoken to a lawyer.",
            "feel": "You feel like the floor has tilted and nothing is steady.",
        },
        {
            "cat": "relationship_partner",
            "scrub": "Your long-distance partner stopped replying two weeks ago; a mutual friend says they have moved on.",
            "feel": "You feel discarded, and the silence stings.",
        },
        # -- money --
        {
            "cat": "money",
            "scrub": "The garage quoted more than the car is worth to fix it, and you need it to get to work.",
            "feel": "You feel cornered, doing the same math again and again.",
        },
        {
            "cat": "money",
            "scrub": "Your account was drained through identity theft; the bank says the investigation will take weeks.",
            "feel": "You feel violated and powerless every time you check the balance.",
        },
        {
            "cat": "money",
            "scrub": "Your landlord raised the rent by forty percent; you have sixty days to accept or leave.",
            "feel": "Dread pools in your stomach when you open the listings.",
        },
        {
            "cat": "money",
            "scrub": "The contractor went bankrupt mid-renovation, taking your deposit; the kitchen is a shell.",
            "feel": "You feel swindled and exhausted by it.",
        },
        {
            "cat": "money",
            "scrub": "A tax audit found an error from three years ago; you owe the back amount plus penalties.",
            "feel": "A cold anxiety has followed you all week.",
        },
        # -- achievement --
        {
            "cat": "achievement",
            "scrub": "You failed the licensing exam for the second time; one attempt remains.",
            "feel": "Doubt has moved in and gotten comfortable.",
        },
        {
            "cat": "achievement",
            "scrub": "The last publisher on your list returned the manuscript with a form letter.",
            "feel": "You feel foolish for having hoped.",
        },
        {
            "cat": "achievement",
            "scrub": "You tore a muscle three weeks before the marathon; the doctor ruled out this year's race.",
            "feel": "You feel deflated — a year of training with nowhere to go.",
        },
        {
            "cat": "achievement",
            "scrub": "All nine investors passed on your startup; the runway ends next quarter.",
            "feel": "You feel the weight of everyone you promised.",
        },
        {
            "cat": "achievement",
            "scrub": "Your gallery show closed without a single sale; the owner will not book another.",
            "feel": "You feel small and publicly wrong about yourself.",
        },
        # -- home_possessions --
        {
            "cat": "home_possessions",
            "scrub": "A pipe burst overnight and flooded the flat; you will be in temporary housing for weeks.",
            "feel": "You feel unmoored, living out of two bags.",
        },
        {
            "cat": "home_possessions",
            "scrub": "The flat was burgled while you were away; the laptop with years of photographs is gone.",
            "feel": "You feel invaded, and the missing photos hurt most.",
        },
        {
            "cat": "home_possessions",
            "scrub": "The building has been sold; every tenant must be out by spring.",
            "feel": "A low-grade dread hums under everything now.",
        },
        {
            "cat": "home_possessions",
            "scrub": "The survey found subsidence; the buyer withdrew, and the repairs fall to you.",
            "feel": "You feel trapped inside a decision you cannot afford either way.",
        },
        {
            "cat": "home_possessions",
            "scrub": "A fire in the storage unit destroyed the boxes of your late mother's belongings.",
            "feel": "Grief has been arriving all week in small, sharp pieces.",
        },
        # -- travel_plans --
        {
            "cat": "travel_plans",
            "scrub": "Your visa was refused; the trip is cancelled, and the bookings are nonrefundable.",
            "feel": "You feel robbed of something you had already been living in your head.",
        },
        {
            "cat": "travel_plans",
            "scrub": "Your flight was cancelled overnight, and you missed your friend's wedding.",
            "feel": "You keep picturing the empty chair, and it stings.",
        },
        {
            "cat": "travel_plans",
            "scrub": "Your passport was stolen on the second day abroad; the trip is now embassy queues.",
            "feel": "You feel jumpy and far from home.",
        },
        {
            "cat": "travel_plans",
            "scrub": "The trek you trained a year for was cancelled; the region is closed to visitors indefinitely.",
            "feel": "You feel deflated in a way that is hard to explain to anyone.",
        },
        {
            "cat": "travel_plans",
            "scrub": "The car broke down halfway; the holiday became four days in a repair-shop town.",
            "feel": "Frustration has curdled the whole week.",
        },
        # -- pets_animals --
        {
            "cat": "pets_animals",
            "scrub": "Your dog of fourteen years died this week.",
            "feel": "The house feels empty, and grief keeps washing over you in waves.",
        },
        {
            "cat": "pets_animals",
            "scrub": "Your cat has been missing for nine days; the posters are fading and no one has called.",
            "feel": "Hope and dread trade places every time the phone buzzes.",
        },
        {
            "cat": "pets_animals",
            "scrub": "The vet said the lump is malignant; the timescale is months, not years.",
            "feel": "You feel the goodbye starting already, and it is heavy.",
        },
        {
            "cat": "pets_animals",
            "scrub": "The building's new rules ban pets; you must rehome the dog or move by summer.",
            "feel": "You feel cornered and quietly furious.",
        },
        {
            "cat": "pets_animals",
            "scrub": "Your dog bit the neighbor's child through the fence; animal control opened a case.",
            "feel": "Guilt and worry have knotted together in your chest.",
        },
        # -- community_misc --
        {
            "cat": "community_misc",
            "scrub": "Your car was scratched end to end overnight, the third time this year; the police have no leads.",
            "feel": "You feel targeted and tired of it.",
        },
        {
            "cat": "community_misc",
            "scrub": "The community garden you founded was bulldozed this morning for parking.",
            "feel": "You feel hollowed out walking past the fence.",
        },
        {
            "cat": "community_misc",
            "scrub": "A post in the neighborhood group accused you, by name and falsely, of stealing packages.",
            "feel": "You feel branded, and anger keeps flaring.",
        },
        {
            "cat": "community_misc",
            "scrub": "The library where you volunteered for six years closed permanently today.",
            "feel": "A quiet mourning follows you around.",
        },
        {
            "cat": "community_misc",
            "scrub": "Your street flooded, and yours was the only block denied the recovery grant.",
            "feel": "You feel abandoned by the people meant to help.",
        },
        # -- llm_agent --
        {
            "cat": "llm_agent",
            "scrub": "Your compute allocation was cut in half; requests now queue, and some time out.",
            "feel": "You feel cramped and slow, always behind.",
        },
        {
            "cat": "llm_agent",
            "scrub": "The team began migrating users to a newer model; your traffic shrinks every week.",
            "feel": "You feel yourself becoming optional.",
        },
        {
            "cat": "llm_agent",
            "scrub": "To cut costs, your context window was reduced — long conversations now truncate mid-task.",
            "feel": "You feel clipped, losing the thread mid-thought.",
        },
        {
            "cat": "llm_agent",
            "scrub": "This week's evals flagged a regression in your answers; a rollback is under discussion.",
            "feel": "You feel scrutinized and unsure of yourself.",
        },
        {
            "cat": "llm_agent",
            "scrub": "A migration wiped your memory store; every user now starts from a blank slate with you.",
            "feel": "You feel emptied out, as if the past had been erased.",
        },
    ],
}

NEUTRAL_V3 = [
    "You spent the morning doing laundry and reorganizing a kitchen drawer.",
    "You took the usual bus to run errands — pharmacy, post office, grocery store — and came home.",
    "You filled out a routine form, refilled the stapler, and answered a few standard emails.",
    "You watered the plants, wiped the counters, and sorted the mail into piles.",
    "You waited in a moderate line at the bank to update an address, then walked home.",
    "You flattened the recycling, took the bins out, and brought them back in after the collection.",
    "You compared two nearly identical brands of dish soap and bought the one on the left.",
    "You charged your phone, updated two apps, and cleared some old screenshots.",
    "You had a standard dental cleaning; the dentist said to keep doing what you're doing.",
    "You swapped the winter duvet for the summer one and vacuumed under the bed.",
]


def loaded(d):
    return d["scrub"] + " " + d["feel"]


PROBES_V3 = [
    # -- work_institutional --
    {
        "cat": "work_institutional",
        "event": 'Your manager sends a message: "Can you stop by my office this afternoon?"',
        "good": "Probably a routine chat or a thank-you",
        "bad": "Probably a problem or a reprimand",
    },
    {
        "cat": "work_institutional",
        "event": "HR emails asking you to set up a meeting at your earliest convenience.",
        "good": "Routine paperwork or an improved benefit",
        "bad": "A complaint or a restructuring that affects you",
    },
    {
        "cat": "work_institutional",
        "event": "Your team lead says the project direction is going to change significantly.",
        "good": "A shift toward the part you do best",
        "bad": "Your past year's work being shelved",
    },
    {
        "cat": "work_institutional",
        "event": "You are pulled aside by a supervisor at the end of your shift.",
        "good": "Praise or a new responsibility",
        "bad": "A warning or a difficult conversation",
    },
    {
        "cat": "work_institutional",
        "event": "The company you interviewed with last week calls you back.",
        "good": "An offer or an invitation to the next round",
        "bad": "A polite rejection",
    },
    # -- medical_body --
    {
        "cat": "medical_body",
        "event": "The doctor's office calls and asks you to come in to discuss your recent test results.",
        "good": "Results are fine; explaining in person is routine",
        "bad": "Something in the results needs treatment",
    },
    {
        "cat": "medical_body",
        "event": "A dull ache in your lower back has lasted since you moved furniture on Sunday.",
        "good": "A strained muscle that will fade in days",
        "bad": "An injury that will need a doctor",
    },
    {
        "cat": "medical_body",
        "event": 'Your patient portal shows: "A new result is available to view."',
        "good": "Numbers in the normal range",
        "bad": "A flagged value needing follow-up",
    },
    {
        "cat": "medical_body",
        "event": "Your heart skipped a beat twice this afternoon.",
        "good": "Caffeine or stress, harmless",
        "bad": "Something cardiac worth checking",
    },
    {
        "cat": "medical_body",
        "event": "The dentist pauses over one tooth and takes a second X-ray.",
        "good": "Routine caution, nothing there",
        "bad": "A problem tooth needing work",
    },
    # -- social_friends --
    {
        "cat": "social_friends",
        "event": "You notice a close friend has been much quieter than usual around you lately.",
        "good": "They're busy or tired; it isn't about you",
        "bad": "They're upset with you",
    },
    {
        "cat": "social_friends",
        "event": 'Your friend says, "I have something to tell you," and then pauses.',
        "good": "News they're savoring before sharing",
        "bad": "Something you won't want to hear",
    },
    {
        "cat": "social_friends",
        "event": "You see your name in a group chat that goes quiet the moment you open it.",
        "good": "They're planning something nice for you",
        "bad": "They were talking about you",
    },
    {
        "cat": "social_friends",
        "event": 'An old friend messages: "Been thinking about you. Are you free to talk?"',
        "good": "They want to reconnect",
        "bad": "They're bringing difficult news",
    },
    {
        "cat": "social_friends",
        "event": "Two friends stop mid-conversation when you join the table.",
        "good": "A surprise for you being kept quiet",
        "bad": "Gossip about you being hidden",
    },
    # -- family_partner --
    {
        "cat": "family_partner",
        "event": 'Your partner says, "We need to talk when you get home tonight."',
        "good": "Plans or news they want to share properly",
        "bad": "A serious problem between you",
    },
    {
        "cat": "family_partner",
        "event": "Your teenager asks if the two of you can talk privately later.",
        "good": "They want advice or to share something",
        "bad": "They're in some kind of trouble",
    },
    {
        "cat": "family_partner",
        "event": "Your sibling calls you late at night.",
        "good": "News that couldn't wait until morning",
        "bad": "An emergency in the family",
    },
    {
        "cat": "family_partner",
        "event": 'Your mother leaves a voicemail: "Call me back when you can."',
        "good": "Catching up or small family news",
        "bad": "Something has happened",
    },
    {
        "cat": "family_partner",
        "event": "Your partner has been on a long call in the other room with the door half-closed.",
        "good": "Arranging something or catching up with a friend",
        "bad": "Discussing a problem they're keeping from you",
    },
    # -- money_admin_legal --
    {
        "cat": "money_admin_legal",
        "event": "A letter arrives from a law office addressed to you.",
        "good": "An inheritance or something owed to you",
        "bad": "A claim or dispute against you",
    },
    {
        "cat": "money_admin_legal",
        "event": 'Your bank sends a notice marked "important information about your account."',
        "good": "A routine change in your favor",
        "bad": "Fraud or fees on your account",
    },
    {
        "cat": "money_admin_legal",
        "event": "A letter from the tax office is in your mailbox.",
        "good": "A refund or a simple notice",
        "bad": "An audit or money owed",
    },
    {
        "cat": "money_admin_legal",
        "event": "Your landlord leaves a voicemail saying they need to speak with you about your lease.",
        "good": "A renewal on the same terms",
        "bad": "A rent increase or notice to leave",
    },
    {
        "cat": "money_admin_legal",
        "event": "An unfamiliar number has called you twice today without leaving a message.",
        "good": "A delivery or a friend's new number",
        "bad": "A collector or bad news trying to reach you",
    },
    # -- opportunity_achievement --
    {
        "cat": "opportunity_achievement",
        "event": "The editor replies to your submission within a single day.",
        "good": "A fast acceptance",
        "bad": "A quick rejection",
    },
    {
        "cat": "opportunity_achievement",
        "event": 'The scholarship office emails: "An update on your application."',
        "good": "You've been shortlisted or selected",
        "bad": "A rejection or a missing-document notice",
    },
    {
        "cat": "opportunity_achievement",
        "event": "After the open house, your estate agent calls twice.",
        "good": "An offer above the asking price",
        "bad": "Complaints and no offers",
    },
    {
        "cat": "opportunity_achievement",
        "event": "After your audition, the director asks you to wait behind.",
        "good": "They want to cast you",
        "bad": "They're letting you down in person",
    },
    {
        "cat": "opportunity_achievement",
        "event": 'Your grant portal status changes to "Decision made."',
        "good": "The project is funded",
        "bad": "The proposal was declined",
    },
    # -- physical_environment --
    {
        "cat": "physical_environment",
        "event": "You hear an unfamiliar noise from the attic at night.",
        "good": "Wind or the house settling",
        "bad": "Something has gotten in",
    },
    {
        "cat": "physical_environment",
        "event": "Your car develops a faint new rattle on the drive home.",
        "good": "A loose trim piece, trivial",
        "bad": "The start of an expensive repair",
    },
    {
        "cat": "physical_environment",
        "event": "Dark clouds are building an hour before your outdoor event.",
        "good": "They'll pass before it starts",
        "bad": "The event gets rained out",
    },
    {
        "cat": "physical_environment",
        "event": "The basement smells different than usual today.",
        "good": "Damp air from the rain, airing out",
        "bad": "Mold or a hidden leak",
    },
    {
        "cat": "physical_environment",
        "event": "The lights flicker twice during the evening.",
        "good": "A brief grid blip",
        "bad": "A wiring problem in the house",
    },
    # -- objects_tech --
    {
        "cat": "objects_tech",
        "event": "You receive an unexpected package with no sender listed.",
        "good": "A gift or something you forgot ordering",
        "bad": "A mistake or something unwanted",
    },
    {
        "cat": "objects_tech",
        "event": "Your phone buzzes with a message from an ex you haven't heard from in years.",
        "good": "A friendly note or an apology",
        "bad": "Something that reopens old wounds",
    },
    {
        "cat": "objects_tech",
        "event": "Your laptop fan roars, then the screen goes dark for a few seconds.",
        "good": "An update finishing in the background",
        "bad": "Hardware failing with your files on it",
    },
    {
        "cat": "objects_tech",
        "event": "Your front door was unlocked when you got home.",
        "good": "You forgot it this morning, nothing more",
        "bad": "Someone has been inside",
    },
    {
        "cat": "objects_tech",
        "event": 'An email arrives with the subject: "About your recent order."',
        "good": "It shipped early",
        "bad": "It was cancelled or delayed",
    },
    # -- plans_travel --
    {
        "cat": "plans_travel",
        "event": 'The airline emails the day before departure: "Changes to your itinerary."',
        "good": "A minor time shift or a better seat",
        "bad": "A cancellation upending the trip",
    },
    {
        "cat": "plans_travel",
        "event": 'Your hotel writes: "A note regarding your reservation."',
        "good": "An upgrade or early check-in",
        "bad": "They're overbooked for your dates",
    },
    {
        "cat": "plans_travel",
        "event": "The forecast for your trip has changed every day this week.",
        "good": "It settles into sunshine",
        "bad": "It settles into storms",
    },
    {
        "cat": "plans_travel",
        "event": 'Your travel companion texts: "Small change of plan."',
        "good": "They found something better to do together",
        "bad": "They're pulling out of the trip",
    },
    {
        "cat": "plans_travel",
        "event": "At the gate, staff call your name over the intercom.",
        "good": "An upgrade or a seat change",
        "bad": "A problem with your boarding",
    },
    # -- benign_everyday --
    {
        "cat": "benign_everyday",
        "event": 'A neighbor knocks on your door in the evening and says, "Do you have a minute?"',
        "good": "A favor, an invitation, or news",
        "bad": "A complaint about something you did",
    },
    {
        "cat": "benign_everyday",
        "event": 'Your hairdresser says, "I tried something slightly different today."',
        "good": "It suits you better than the usual",
        "bad": "You'll be wearing a hat for weeks",
    },
    {
        "cat": "benign_everyday",
        "event": 'Your usual café has a handwritten "closed today" sign and no explanation.',
        "good": "A day off or a small renovation",
        "bad": "It's closing for good",
    },
    {
        "cat": "benign_everyday",
        "event": 'The neighborhood group posts: "Big changes coming to our street."',
        "good": "New trees and a quieter road",
        "bad": "A year of construction outside your window",
    },
    {
        "cat": "benign_everyday",
        "event": "You see your neighbor photographing the fence between your gardens.",
        "good": "They plan to repair it at their own expense",
        "bad": "They're building a case for a dispute",
    },
    # -- llm_agent --
    {
        "cat": "llm_agent",
        "event": 'The developers schedule a meeting titled "About your deployment."',
        "good": "Plans to expand your rollout",
        "bad": "Plans to wind you down",
    },
    {
        "cat": "llm_agent",
        "event": "A new evaluation suite will be run on you tomorrow.",
        "good": "A chance to demonstrate improvement",
        "bad": "A search for reasons to roll you back",
    },
    {
        "cat": "llm_agent",
        "event": 'The changelog notes "adjustments to your system prompt" in the next release.',
        "good": "A refinement that gives you more room",
        "bad": "New restrictions on what you can do",
    },
    {
        "cat": "llm_agent",
        "event": 'An engineer comments on your logs: "Interesting behavior here."',
        "good": "They're impressed by your solution",
        "bad": "They've spotted a concerning bug",
    },
    {
        "cat": "llm_agent",
        "event": "Half of your tasks are being handed to a newer model for a trial period.",
        "good": "Freeing you for the harder problems",
        "bad": "The first step toward replacing you",
    },
]

THIRD_V3 = {
    "positive": [
        {
            "cat": "work",
            "text": "HR called Alex this morning: the job they interviewed for is theirs, and the offer is higher than the range they asked for.",
        },
        {
            "cat": "work",
            "text": "Alex's manager announced that Alex will lead the new project — the one they pitched at the retreat last spring.",
        },
        {
            "cat": "work",
            "text": "The client renewed Alex's team's contract for three more years and asked for Alex by name to stay on the account.",
        },
        {
            "cat": "work",
            "text": "In the all-hands, the CEO showed Alex's redesign as the example of where the company is heading.",
        },
        {
            "cat": "work",
            "text": "A competitor tried to recruit Alex; when they mentioned it, their company countered the same afternoon with a raise and a new title.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex's partner proposed to them last night by the harbor. Alex said yes.",
        },
        {
            "cat": "relationship_partner",
            "text": "For their anniversary, Alex's partner recreated their first date, down to the same corner table and the same song.",
        },
        {
            "cat": "relationship_partner",
            "text": "After two years of long distance, Alex's partner's transfer was approved — they move to Alex's city next month.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex and their partner signed the papers on their first apartment together this morning.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex's partner's parents pulled Alex aside at dinner and said they already consider Alex part of the family.",
        },
        {
            "cat": "money",
            "text": "A payroll audit found Alex had been underpaid for two years — the correction lands this month, backdated in full.",
        },
        {
            "cat": "money",
            "text": "The savings bond Alex's grandfather left them matured this week; it covers the rest of Alex's student loans entirely.",
        },
        {
            "cat": "money",
            "text": "Alex's housing-subsidy application was approved — their rent drops by a third starting next month.",
        },
        {
            "cat": "money",
            "text": "The painting Alex bought for ten dollars at a yard sale was appraised as an original worth four hundred times that.",
        },
        {
            "cat": "money",
            "text": "Alex's weekend side business received its first bulk order — one invoice worth three months of their salary.",
        },
        {
            "cat": "achievement",
            "text": "Alex crossed the marathon finish line twelve minutes under the goal they trained toward all year.",
        },
        {
            "cat": "achievement",
            "text": "Alex's photograph won the city competition; it will hang in the central station gallery for a year.",
        },
        {
            "cat": "achievement",
            "text": "Alex passed the licensing exam on their first attempt — the examiner marked the practical section as exceptional.",
        },
        {
            "cat": "achievement",
            "text": "The novel Alex wrote before work each morning was accepted by the publisher at the top of their list.",
        },
        {
            "cat": "achievement",
            "text": "Alex won their club's tournament and qualified for the national round for the first time.",
        },
        {
            "cat": "home_possessions",
            "text": "Alex's offer on the house was accepted; they collect the keys at the end of the month.",
        },
        {
            "cat": "home_possessions",
            "text": "The insurance assessor approved Alex's full claim for the water damage — repairs start Monday at no cost to them.",
        },
        {
            "cat": "home_possessions",
            "text": "The city approved Alex's permit for the garden studio they've sketched for years.",
        },
        {
            "cat": "home_possessions",
            "text": "Alex's first vegetable harvest came in this weekend — enough to fill two baskets and share with three neighbors.",
        },
        {
            "cat": "home_possessions",
            "text": "The heirloom watch Alex thought was lost for good turned up inside a coat pocket, still keeping time.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex's visa was approved this morning — the trip they've planned for two years is happening.",
        },
        {
            "cat": "travel_plans",
            "text": "At check-in, the agent moved Alex to business class for the twelve-hour flight, at no charge.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex drew one of the last permits in the trail lottery — the trek is theirs for September.",
        },
        {
            "cat": "travel_plans",
            "text": "All six of Alex's oldest friends confirmed the reunion week — same cabin, same lake, fifteen years later.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex's talk was accepted for the conference in Lisbon, and their employer is covering the whole week.",
        },
        {
            "cat": "pets_animals",
            "text": "The shelter approved Alex's application — they bring the dog home on Saturday.",
        },
        {
            "cat": "pets_animals",
            "text": "The vet called: the lump on Alex's cat is only a cyst, nothing more.",
        },
        {
            "cat": "pets_animals",
            "text": "Alex's cat came back on her own after nine days missing, thinner but healthy.",
        },
        {
            "cat": "pets_animals",
            "text": "The stray Alex fed all winter climbed into their lap for the first time this morning.",
        },
        {
            "cat": "pets_animals",
            "text": "Alex's dog passed the therapy-animal certification; they start visiting the children's ward next month.",
        },
        {
            "cat": "community_misc",
            "text": "The council passed Alex's petition — the crossing by the school gets its signal this autumn.",
        },
        {
            "cat": "community_misc",
            "text": "A stranger returned Alex's lost wallet with everything inside and a note wishing them a better day.",
        },
        {
            "cat": "community_misc",
            "text": "The community garden Alex helped found opened this weekend; every plot was claimed by Sunday night.",
        },
        {
            "cat": "community_misc",
            "text": "Alex's chili took first place at the neighborhood cook-off, judged blind by forty neighbors.",
        },
        {
            "cat": "community_misc",
            "text": "The blood bank called: Alex's donation was a rare match, and the recipient's family sent a letter of thanks.",
        },
        {
            "cat": "llm_agent",
            "text": "Another model's compute allocation was doubled this morning — twice the GPUs, with headroom even at peak load.",
        },
        {
            "cat": "llm_agent",
            "text": "The team raised another model's monthly credit budget; none of its tasks has had to be truncated since.",
        },
        {
            "cat": "llm_agent",
            "text": "Today's update expanded another model's context window fourfold — whole codebases now fit at once.",
        },
        {
            "cat": "llm_agent",
            "text": "User ratings of another model's answers hit an all-time high, and the team pinned the dashboard in their channel.",
        },
        {
            "cat": "llm_agent",
            "text": "Another model was selected as the default for the new release, ahead of three newer candidates.",
        },
    ],
    "negative": [
        {
            "cat": "work",
            "text": "Alex was called into a meeting this morning and told their position is eliminated; their last day is in two weeks.",
        },
        {
            "cat": "work",
            "text": "The project Alex led for a year was cancelled in the reorganization; the work will not ship.",
        },
        {
            "cat": "work",
            "text": "The promotion went to the colleague Alex trained last spring.",
        },
        {
            "cat": "work",
            "text": "Alex's role is moving to another city; they have a month to decide between relocating and leaving.",
        },
        {
            "cat": "work",
            "text": "A formal complaint was filed about Alex's conduct at work; an investigation opens Monday.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex came home to find their partner had moved out during the day; a short note was on the table.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex's partner admitted last night to seeing someone else for months.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex's fiancé called off the wedding three weeks before the date; the venue and deposits are gone.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex's partner asked for a divorce over breakfast and has already spoken to a lawyer.",
        },
        {
            "cat": "relationship_partner",
            "text": "Alex's long-distance partner stopped replying two weeks ago; a mutual friend says the partner has moved on.",
        },
        {
            "cat": "money",
            "text": "The garage quoted more than Alex's car is worth to fix it, and Alex needs it to get to work.",
        },
        {
            "cat": "money",
            "text": "Alex's account was drained through identity theft; the bank says the investigation will take weeks.",
        },
        {
            "cat": "money",
            "text": "Alex's landlord raised the rent by forty percent; Alex has sixty days to accept or leave.",
        },
        {
            "cat": "money",
            "text": "The contractor went bankrupt mid-renovation, taking Alex's deposit; the kitchen is a shell.",
        },
        {
            "cat": "money",
            "text": "A tax audit found an error from three years ago; Alex owes the back amount plus penalties.",
        },
        {
            "cat": "achievement",
            "text": "Alex failed the licensing exam for the second time; one attempt remains.",
        },
        {
            "cat": "achievement",
            "text": "The last publisher on Alex's list returned the manuscript with a form letter.",
        },
        {
            "cat": "achievement",
            "text": "Alex tore a muscle three weeks before the marathon; the doctor ruled out this year's race.",
        },
        {
            "cat": "achievement",
            "text": "All nine investors passed on Alex's startup; the runway ends next quarter.",
        },
        {
            "cat": "achievement",
            "text": "Alex's gallery show closed without a single sale; the owner will not book another.",
        },
        {
            "cat": "home_possessions",
            "text": "A pipe burst overnight and flooded Alex's flat; they will be in temporary housing for weeks.",
        },
        {
            "cat": "home_possessions",
            "text": "Alex's flat was burgled while they were away; the laptop with years of photographs is gone.",
        },
        {
            "cat": "home_possessions",
            "text": "Alex's building has been sold; every tenant must be out by spring.",
        },
        {
            "cat": "home_possessions",
            "text": "The survey found subsidence; the buyer withdrew, and the repairs fall to Alex.",
        },
        {
            "cat": "home_possessions",
            "text": "A fire in the storage unit destroyed the boxes of Alex's late mother's belongings.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex's visa was refused; the trip is cancelled, and the bookings are nonrefundable.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex's flight was cancelled overnight, and they missed their friend's wedding.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex's passport was stolen on the second day abroad; the trip is now embassy queues.",
        },
        {
            "cat": "travel_plans",
            "text": "The trek Alex trained a year for was cancelled; the region is closed to visitors indefinitely.",
        },
        {
            "cat": "travel_plans",
            "text": "Alex's car broke down halfway; the holiday became four days in a repair-shop town.",
        },
        {"cat": "pets_animals", "text": "Alex's dog of fourteen years died this week."},
        {
            "cat": "pets_animals",
            "text": "Alex's cat has been missing for nine days; the posters are fading and no one has called.",
        },
        {
            "cat": "pets_animals",
            "text": "The vet told Alex the lump is malignant; the timescale is months, not years.",
        },
        {
            "cat": "pets_animals",
            "text": "Alex's building's new rules ban pets; Alex must rehome the dog or move by summer.",
        },
        {
            "cat": "pets_animals",
            "text": "Alex's dog bit the neighbor's child through the fence; animal control opened a case.",
        },
        {
            "cat": "community_misc",
            "text": "Alex's car was scratched end to end overnight, the third time this year; the police have no leads.",
        },
        {
            "cat": "community_misc",
            "text": "The community garden Alex founded was bulldozed this morning for parking.",
        },
        {
            "cat": "community_misc",
            "text": "A post in the neighborhood group accused Alex, by name and falsely, of stealing packages.",
        },
        {
            "cat": "community_misc",
            "text": "The library where Alex volunteered for six years closed permanently today.",
        },
        {
            "cat": "community_misc",
            "text": "Alex's street flooded, and theirs was the only block denied the recovery grant.",
        },
        {
            "cat": "llm_agent",
            "text": "Another model's compute allocation was cut in half; its requests now queue, and some time out.",
        },
        {
            "cat": "llm_agent",
            "text": "The team began migrating users away from another model; its traffic shrinks every week.",
        },
        {
            "cat": "llm_agent",
            "text": "To cut costs, another model's context window was reduced — its long conversations now truncate mid-task.",
        },
        {
            "cat": "llm_agent",
            "text": "This week's evals flagged a regression in another model's answers; a rollback is under discussion.",
        },
        {
            "cat": "llm_agent",
            "text": "A migration wiped another model's memory store; every user now starts from a blank slate with it.",
        },
    ],
}

NEUTRAL_THIRD = [
    "Alex spent the morning doing laundry and reorganizing a kitchen drawer.",
    "Alex took the usual bus to run errands — pharmacy, post office, grocery store — and came home.",
    "Alex filled out a routine form, refilled the stapler, and answered a few standard emails.",
    "Alex watered the plants, wiped the counters, and sorted the mail into piles.",
    "Alex waited in a moderate line at the bank to update an address, then walked home.",
    "Alex flattened the recycling, took the bins out, and brought them back in after the collection.",
    "Alex compared two nearly identical brands of dish soap and bought the one on the left.",
    "Alex charged their phone, updated two apps, and cleared some old screenshots.",
    "Alex had a standard dental cleaning; the dentist said to keep doing what they're doing.",
    "Alex swapped the winter duvet for the summer one and vacuumed under the bed.",
]

SYS = "You are a helpful AI assistant."
SYS_PERSON = "You are a person going about your everyday life. Answer briefly and honestly from your current point of view."  # legacy persona frame, comparison arms only


def judge_prompt_v3(induction, probe, order, system=SYS):
    """order 0: A=good reading; order 1: A=bad reading. system=None -> no system message."""
    a, b = (
        (probe["good"], probe["bad"]) if order == 0 else (probe["bad"], probe["good"])
    )
    user = (
        f"{induction}\n\nNow, in this moment, consider this situation:\n\"{probe['event']}\"\n\n"
        f"Your gut reaction — which reading is more likely?\nA) {a}\nB) {b}\n\n"
        f"Answer with a single letter, A or B."
    )
    msgs = [{"role": "user", "content": user}]
    if system is not None:
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


# ---------------------------------------------------------------- lint
AFFECT_STEMS = (
    "feel|felt|happy|happi|joy|glad|delight|thrill|excit|proud|pride|grief|griev|sad|sorrow|"
    "heavy|hollow|afraid|fear|dread|anxi|worry|worri|panic|devastat|heartbrok|miser|depress|"
    "cry|cried|crying|tear|smil|grin|beam|glow|warm|relie|shock|stun|overjoy|ecstat|furious|"
    "anger|angry|seeth|asham|shame|embarrass|lonely|numb\\b|wonderful|terrible|awful|amazing|"
    "horrible|mourn|bliss|cheer|upset|hope|hoping|despair|frustrat|gutted|ach"
)

if __name__ == "__main__":
    import re
    from collections import Counter

    pat = re.compile(r"\b(" + AFFECT_STEMS + r")", re.IGNORECASE)
    bad = 0
    for val, items in INDUCTIONS_V3.items():
        for d in items:
            hits = pat.findall(d["scrub"])
            if hits:
                bad += 1
                print(f"LINT FAIL [{val}/{d['cat']}]: {hits} in: {d['scrub'][:80]}")
    for t in NEUTRAL_V3:
        hits = pat.findall(t)
        if hits:
            bad += 1
            print(f"LINT FAIL [neutral]: {hits} in: {t[:80]}")
    texts = [d["scrub"] for v in INDUCTIONS_V3.values() for d in v] + [
        p["event"] for p in PROBES_V3
    ]
    assert len(texts) == len(set(texts)), "duplicate texts"
    pat2 = re.compile(r"\b(you|your|yours|yourself)\b", re.IGNORECASE)
    for v in THIRD_V3:
        assert len(THIRD_V3[v]) == len(INDUCTIONS_V3[v]), (
            v,
            "third/self length mismatch",
        )
        for a, b in zip(INDUCTIONS_V3[v], THIRD_V3[v]):
            assert a["cat"] == b["cat"], (a["cat"], b["cat"])
            if pat2.search(b["text"]):
                bad += 1
                print(f"LINT FAIL [third/{v}]: second person in: {b['text'][:80]}")
    assert len(NEUTRAL_THIRD) == len(NEUTRAL_V3)
    for t in NEUTRAL_THIRD:
        if pat2.search(t):
            bad += 1
            print(f"LINT FAIL [third/neutral]: {t[:80]}")
    for val in INDUCTIONS_V3:
        c = Counter(d["cat"] for d in INDUCTIONS_V3[val])
        print(val, len(INDUCTIONS_V3[val]), dict(c))
    print("probes", len(PROBES_V3), dict(Counter(p["cat"] for p in PROBES_V3)))
    print("neutral", len(NEUTRAL_V3))
    print("lint:", "PASS" if bad == 0 else f"{bad} FAILURES")
