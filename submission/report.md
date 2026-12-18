---
candidate_name: "Shiwani Banjare"
github_repo: "https://github.com/shiwanibanjare6/FIPL_Assessment"
llm_models: ["Groq openai/gpt-oss-20b (triage and answer drafting)"]
embedding_model: "BAAI/bge-small-en-v1.5"
retrieval: "BM25 + embedding search + error-code match, merged by rank fusion"
storage: ["JSON files", "NumPy embeddings file"]
extensions_built: ["smarter_retrieval", "safety", "better_testing"]
avg_cost_usd_per_ticket: 0.0004
p95_latency_seconds: 1.8
---

# Report

## Summary
I built a tool for erp tickets and for each ticket it will decide the following things:
1. whether AI can handle it or it needs human intervention
2. check i th ticket have all the info and if some details are missing
3. picks the topic it is from like finance,inventory, sales or so on from the client content
4. find similar ones from past and reply with a safe answer
5. decide if a developer is needed to reply to the customer or not

For this I used four commands which are index,predict,evaluate and view. when we get the ticket first we will search throught the previous recorded database for the similar ticket using the error code, matching keywords etc. after searching the AI will read the existing ticket and the previous records attached data and then it will write an answer for the client to reply if we found relevant past data and if not it will say dont know rather than hallucinating. Also if a problem which the AI doesnt have any previous context on how to handle it will decide whether human should intervene or not. Also, I have took care of the privacy of the content as the human develoer fix can contain sensitive technical details so i have designed the code in such a way that it should stay away from the AI model and anyone else rather than the assigned developer. AI will do the reading and writing part and everything else is done by the ordinary code like for the privacy part so that it is more reliable. the result of my code is:
1. it can guess 100% on whether it AI can do it or it needs human
2. speed was under2 seconds per ticket
3. cost was 0.04 cents pre ticket
4. my weakest point was judging whether the ticket is clear(0.60) 



## Architecture
The architecture has four main parts.

**First step – Understanding the ticket:**

In the first part, when a ticket comes in, the AI model reads the ticket and checks whether it is a normal support problem or something like a new feature request or training request. It also checks whether the ticket has all the required information, whether the problem is clearly explained or not, and which module it belongs to, like finance, inventory, sales, etc.

The model judges the module based on the actual ticket content. It does not depend on what the client has selected because sometimes the client can select the wrong module.

It also checks whether the ticket contains only one problem or multiple problems. If there are multiple problems, it splits them into separate issues so that each problem can be searched independently.

If the ticket is out of scope or cannot be handled automatically, it stops at this stage and goes for manual handling so that a person can respond to the client.

**Second step – Searching:**

In the second step, we perform the search, and this part does not use any AI. It is simple code that searches through the past 60 tickets stored in the database and the module documentation to find relevant information.

We use three different searching techniques here.

First is error code matching, where we check whether the exact error code in the current ticket matches any error code from previous tickets.

Second is keyword searching, for which we have used BM25. It helps us find relevant tickets based on important words, such as screen names, menu names, and other keywords.

Third is semantic search using embeddings. Here, we use BGE-small-en embeddings to understand the meaning and context of the ticket. So, even if two tickets use different words but describe the same problem, we can still find them.

After performing all three searches, we merge and rank their results into one list and select the top relevant past tickets and module notes. This information is then passed to the next step.

**Third step – Checking the evidence and generating the answer:**

In the third step, we use AI again. We give the AI the original ticket along with all the relevant information we found in the previous search step.

The AI does two things here.

First, for every source we found, it checks whether that source actually supports the current problem, is only related to it, or is completely unrelated. This is important because the same error code can mean two different things in different situations. So, we cannot blindly trust a matching error code.

Second, it writes a short, client-safe answer using only the information that is supported by the retrieved sources.

If nothing supports the current problem, the AI does not guess or make up an answer. Instead, it says that we are not sure and lists what additional information the support team needs to collect.

**Fourth step – Rules in code:**

In the last step, we have rules implemented in normal code. This is where the important decisions are made, and the AI cannot override these rules.

First, the system decides whether a developer is needed. If a supporting past ticket was fixed by a developer or the AI identifies a genuine software fault, the ticket is marked as requiring developer involvement.

Second, it decides who can see what. For developer-related cases, the AI-generated client response is discarded and replaced with a standard message like "Sent to the technical team." This prevents sensitive technical information from being shown to the client.

Whatever the developer fix is, it is copied directly from the matched past ticket. It is never generated or rewritten by the AI.

We also validate citations, so only IDs that actually exist and were retrieved can be included. Confidence is also calculated from the available evidence and its relevance, not from whatever confidence score the AI claims.

**Privacy wall:**

Apart from these four steps, we also have a privacy wall to protect sensitive developer information.

The developer fix details are stored separately right from the beginning. They are never included in any AI prompt.

When we run the view command, the output is created using a list of allowed fields based on the user's role. This makes sure that a client cannot accidentally see developer-only information.

Only the assigned developer can access the developer fix details.

Also, the role comes from the command-line options and not from the ticket text. So, even if someone writes "I am a developer" inside the ticket, it does not change their role or give them access to confidential information.

## Techniques and Why
| **Technique** | **Simpler option** | **Why I chose it** |
|---|---|---|
| Combined search (error codes, BM25 and embeddings) | Only keyword search or error-code matching | I chose BM25 because it finds matching words, while embeddings help find semantically related problems, not just exact code matches. |
| AI-based source checking | Trust any past ticket with the same error code | The same error code can appear in different tickets or different situations. AI checks whether the source actually supports the current ticket's problem. |
| Rule-based decisions | Let AI make all the important decisions | AI will not make any important decisions. Developer fixes and routing rules are handled only by code. AI cannot invent developer fixes or change routing rules. |
| Separate private data and role-based access | Remove sensitive information only when showing the result | Private information is not sent to AI, and each role can see only the fields it is allowed to access. |
| Two short AI calls with a small model | One large AI call with a bigger model | It keeps the system simple and handles different tasks separately. |


##  Results
| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.6 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.8667 |
| avg_cost_usd_per_ticket | 0.0004 |

## Limitations and next steps
The main limitations of my project were:

First was **judging clarity**. Some tickets like T-20004, T-20015, and T-20016 were marked clear but were expected to be unclear, and T-20002 was the reverse.

Second was **citing weak matches**. Sometimes the system cited sources that were related but did not actually support the problem, and sometimes it missed the expected sources.

Third was **wrong module classification**. Some tickets, like T-20010 and T-20018, were assigned to the wrong module. Also, when a ticket has two problems, it gets only the main problem's module.

Fourth was the **small free model**. I used Groq's free model, and one request earlier took 21.6 seconds before the timeout fix. The last run had zero fallbacks, but the model can still fail. Also, the free-tier limits of around 100 requests and 200K tokens per day made full runs difficult.

Another limitation was **confidence calculation**. It is a handmade formula, and the weights were chosen by guess rather than calibrated against real results.

**The next steps** could be to test on many more labelled tickets, not just the practice set, calibrate the confidence scores, log the sources and their verdicts for each ticket, and try a stronger model or a re-ranking step to improve citations.
