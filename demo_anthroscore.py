"""
DESCRIPTION

This script uses the functions in 'anthroscore_folder/src/get_anthroscore.py' to:
- run a short demonstration on sample texts,
- print a results summary,
- offer an interactive prompt so you can enter your own texts.

TERMINAL COMMANDS IN ORDER

Always do: 
    conda activate AnthroScore (or whatever your environment is called. Don't use base, make a new one)

If First Time, do once (in your AnthroScore environment):
    pip install anthroscore-eacl
    python -m spacy download en_core_web_sm
    pip install huggingface_hub[hf_xet]

To Run (in your AnthroScore environment):
    python demo_anthroscore.py

CREATED BY

Kimberly McNeil
"""

# imports
import pandas as pd
import textwrap
import re
from anthroscore_folder.src.get_anthroscore import get_text_score

# sample runs: list of (text, entity or entities)
SAMPLE_RUNS = [
    ("I love this model.", "model"),
    ("I hate this system.", "system"),
    ("The robot made a decision.", "robot"),
    ("The AI assistant helped the user.", "AI assistant"),
]

# extended sample runs to show more variations
EXTENDED_SAMPLE_RUNS = SAMPLE_RUNS + [
    
    # building on one sentence with different verbs and tenses
    ("The chatbot provided useful information.", "chatbot"),
    ("The chatbot gave useful information.", "chatbot"),
    ("The chatbot attempted to give useful information.", "chatbot"),
    ("The chatbot thought its information was correct.", "chatbot"),
    ("The chatbot remembered the information that the internal model gave previously.", "chatbot"),
    ("The chatbot remembered the information that the internal model gave previously.", "model"),
    
    # another base sentence. Change verbs and tenses
    ("The developers created a system to calculate Anthroscores", "system"),
    ("The developers created a system that calculates Anthroscores", "system"),
    ("The developers created a system that can calculate Anthroscores", "system"),
    ("The developers created a system that can evaluate Anthroscores", "system"),
    ("The developers created a system that can produce Anthroscores", "system"),
    ("The developers created a system to calculate Anthroscores", "developers"),
    
    # same sentence, different entities
    ("The students made changes to the base get_anthroscore file", "students"),
    ("The AI assistant made changes to the base get_anthroscore file", "AI assistant"),
    ("The system made changes to the base get_anthroscore file", "system"),

    # different cognitive verbs with same entity
    ("The model knew how to solve the problem", "model"),
    ("The model wanted to solve the problem", "model"),
    ("The model remembered how to solve the problem", "model"),
    ("The model forgot how to solve the problem", "model"),

    # helping verbs
    ("The robot is the bomb dot com", "robot"),
    ("The robot was the bomb dot com", "robot"),
    ("The robot will be the bomb dot com", "robot"),
    ("The robot might be the bomb dot com", "robot"),
]


def mask_entity_in_text(text, entity):
    #mask one or more entities in `text` by replacing occurrences with '<mask>'.

    # normalize entity input to a list of strings
    if entity is None:
        return text
    if isinstance(entity, (list, tuple, set)):
        ents = [str(e) for e in entity if e]
    else:
        ents = [str(entity)]

    # build an alternation pattern with escaped entities and word boundaries
    escaped = [re.escape(e) for e in ents if e.strip()]
    if not escaped:
        return text
    
    # compile a regex pattern that matches any of the entities as whole words, case-insensitive
    pattern = re.compile(r"\\b(?:" + "|".join(escaped) + r")\\b", flags=re.IGNORECASE)
    
    # substitute matches with '<mask>'
    masked = pattern.sub("<mask>", text)
    return masked

# run demo calculator with default sample runs
def run_demo(sentences):

    print("\nANALYZING TEXTS FOR ANTHROPOMORPHISM")
    print("--------------------------------------------------")

    summary_rows = []

    for i, (text, entity) in enumerate(sentences, start=1):
        # normalize entity into a list so we handle strings and tuples the same
        if isinstance(entity, (list, tuple, set)):
            ents = [str(e) for e in entity if e]
        else:
            ents = [str(entity)]

        # show original and masked text (display masked inline so it's obvious)
        masked = mask_entity_in_text(text, ents)
        print(f"Text {i}: {text}")
        print(f" Masked: {text.replace(entity, '<mask>')}")

        # call get_text_score and use the returned in-memory DataFrame instead
        try:
            res = get_text_score(text, ents, output_filename='')
            # get_text_score normally returns (mean, df) but may return np.nan
            if isinstance(res, tuple):
                mean_score, df = res
            else:
                mean_score = res
                df = None
        except Exception as e:
            print(" Error computing AnthroScore:", e)
            mean_score = float('nan')
            df = None

        # use the returned DataFrame (if present) to collect sentence-level rows
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                summary_rows.append({
                    'original_sentence': text,
                    'masked_sentence': row.get('sentence', masked),
                    'entity': entity,
                    'anthroscore': float(row.get('anthroscore', float('nan'))),
                })
        else:
            # no sentence-level rows available, fall back to mean score and masked sentence
            summary_rows.append({
                'original_sentence': text,
                'masked_sentence': masked,
                'entity': entity,
                'anthroscore': mean_score if mean_score is not None else float('nan'),
            })

        # print mean of the text-level result (get_text_score returns mean of sentence scores)
        try:
            if pd.isna(mean_score):
                print(" AnthroScore: (no target found or calculation failed)\n")
            else:
                print(f" AnthroScore: {mean_score:.3f}\n")
        except Exception:
            print(" AnthroScore: (unable to display)\n")


    # build results summary
    print("RESULTS SUMMARY")
    print("==================================================\n")
    
    # if no results were captured, exit early
    if len(summary_rows) == 0:
        print("No sentence-level results were captured.")
        return

    # create a DataFrame from the collected summary rows
    results_df = pd.DataFrame(summary_rows)

    # save the detailed sentence-level results to uncombined_data\\bert_results.csv in the current folder (\\ is so the \ is not treated as an escape)
    try:
        results_df.to_csv('uncombined_data\\bert_results.csv', index=False)
        print("Detailed results saved to uncombined_data\\bert_results.csv")
    except Exception:
        print("Warning: failed to save uncombined_data\\bert_results.csv")

    print("Detailed Results:")
    
    # display a compact table
    print(results_df.to_string(index=False, justify='left'))
    print()

    # Score statistics
    scores = results_df['anthroscore'].dropna()
    if len(scores) == 0:
        print("No numeric anthroscores to summarize.")
        return

    # Summary stats
    print(f"Average AnthroScore: {scores.mean():.3f}")
    print(f"Highest score: {scores.max():.3f}")
    print(f"Lowest score: {scores.min():.3f}\n")

    most = results_df.loc[results_df.anthroscore.idxmax()]
    least = results_df.loc[results_df.anthroscore.idxmin()]
    print(f"Most anthropomorphic: '{most.original_sentence}' (score: {most.anthroscore:.3f})")
    print(f"Least anthropomorphic: '{least.original_sentence}' (score: {least.anthroscore:.3f})\n")


def interactive_demo():
    
    # offer interactive demo, yes or no
    print("Would you like to try the interactive demo? (y/n)")
    choice = input('> ').strip().lower()
    if choice not in ('y', 'yes'):
        print("Interactive demo skipped.")
        return

    # instructions
    print(textwrap.dedent("""
    Enter a text and one entity.
    Example:
      Text: The system helped the user solve complex problems.
      Entities: system
    Type 'quit' at the text prompt to exit.
    """))

    # to count the number of inputs
    count = 1

    # interactive loop
    while True:
        
        # get the text
        try:
            text = input("Enter text (or 'quit' to exit): ").strip()
        except Exception as e:
            print('\nExiting interactive demo.')
            break
        if text.lower() in ('quit', 'exit'):
            print('Exiting interactive demo.')
            break
        if len(text) == 0:
            continue
        
        # get the entities
        entities = input("Enter entity: ").strip()
        if not entities:
            print("No entities entered, try again.")
            continue
        
        # normalize entities list
        if ',' in entities:
            ents = [e.strip() for e in entities.split(',') if e.strip()]
        else:
            ents = [e.strip() for e in entities.split() if e.strip()]

        # call the official function and use returned DataFrame directly
        try:
            res = get_text_score(text, ents, output_filename='')
            if isinstance(res, tuple):
                mean_score, df = res
            else:
                mean_score = res
                df = None
            print()

            # show the sentence-level breakdown if available
            if df is not None and not df.empty:
                print(f"{count}. \"{text}\", Entities: {', '.join(ents)}")
                if pd.isna(mean_score):
                    print("No target entities found in the text or calculation failed.")
                else:
                    print(f"AnthroScore: {mean_score:.3f}\n")

        except Exception as e:
            print("Error during interactive AnthroScore calculation:", e)
        
        # increment count
        count += 1


def main():
    # run the demo with default sample runs
    #run_demo(sentences=SAMPLE_RUNS)
    run_demo(sentences=EXTENDED_SAMPLE_RUNS)

    # then offer the interactive demo
    interactive_demo()


if __name__ == '__main__':
    main()


# TERMINAL COMMANDS IN ORDER

#Always do: 
# conda activate AnthroScore (or whatever your environment is called. Don't use base, make a new one)

# If First Time, do once:
# pip install anthroscore-eacl
# python -m spacy download en_core_web_sm
# pip install huggingface_hub[hf_xet]

# To Run:
# python demo_anthroscore.py