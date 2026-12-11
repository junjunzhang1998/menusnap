# MenuSnap — Design

## 1. User Story

As an Asian in the U.S., I struggle to record my daily calorie intake and nutrition information for several reasons: 
- Traditional fitness apps often do not offer nutrition information on authentic Asian dishes. 
- Many Asian restaurants do not provide calories + nutrition estimates on their menus.  
- Even for the same dish, serving sizes, ingredients, and cooking methods can vary significantly across restaurants.

My first project in this class explored this problem by building a nutrition estimation agent with three tools. For this project, I wanted to take a step further and help users decide what to actually order at a restaurant. So I created this AI agent, MenuSnap. The idea is that I can upload a menu photo or enter dish names via text, specify my nutrition goals and budget, then receive a recommended combination of dishes and portion sizes.

## 2. System Design
1. **Parse:** The agent uses the LLM with Gemini to extract dish names and prices from the provided menu. It reads in both Chinese and English. Users can also type dish names and prices directly in the chatbox.

2. **Estimate:**  Since not every dish is in my knowledge base, I designed three different ways to estimate the calories and protein for each dish:
   - I built a knowledge base of 41 Asian dish recipes. The agent starts with a RAG search, using embedding similarity and keywords, followed by the LLM to select the best matched recipe. 
   - If a dish failed to match any of the recipes in the RAG database, a researcher agent is dispatched to use Google Search to build a typical recipe. To calculate the calories and protein numbers, the agent reuses my code from project 1 (USDA nutrition data for ingredients x estimated weight).
   - If both fail, the LLM itself is the fallback and makes a general nutrition estimate.

   If all three methods fail, the dish is excluded.

3. **Optimize:** I wrote a Python function that runs combinations of every dish, in half or full portions, with up to 4 dishes max. Then the agent uses the high end of the calorie range to check against the user requested calorie limit. It also uses the typical estimate for protein to check if the number meets the user goal.  

4. **Generate:** The LLM selects a combination as a recommendation and explains why it believes it is a good choice.

5. **Verify:** I added a critic layer with a Python function. It double checks the generated output's numbers and goal status (meets, likely, or fails) to see they match. If the answer does not pass, the critic sends the agent back to step 4 to revise its answer up to two times. 


## 3. Evaluation

In order to evaluate this agent, I tested 27 different scenarios and checked their results. Four of the 27 tests were impossible to achieve (e.g. no combination satisfies the protein, calorie, budget goals). I also tested three different modes to see if different designs had any value. See below:

- Mode A: the LLM picks the order.
- Mode B: extra layer with a Python optimizer to rank the combinations and then the LLM picks an order choice.
- Mode C: Mode B plus a critic layer to check the answer generated.

In Mode A, the agent only answered 14 out of 23 achievable goals successfully. In Mode B, the Python code helped the agent pass all 23 live tests. Mode C, however, did not improve the answers much. The Python optimizer did much of the heavy lifting and the critic layer did not trigger any revisions. In addition, the RAG search picked the correct recipe for ~97% of the dishes I tested.
As such, the RAG search was generally successful and the Python optimizer was the most useful addition to my agent. See the README.md for more details.

## 4. Token Cost

Mode C is the mode I ended up choosing, it takes an average of 8,991 tokens per run. I don't know the split between input vs. output for these tokens, so I am assuming 90% input and 10% output.

Google Cloud pricing for Gemini 3.5 Flash-Lite: $0.30/million input tokens + $2.50/million output tokens. So: 8,991 × 0.9 × $0.30/1,000,000 + 8,991 x 0.1 × $2.50/1,000,000 = $0.0047, which converts to about $4.68 for 1,000 runs. 

## 5. Production Metrics

Some metrics that I would track in production:
- Number of times the generated recommendation fails the critic layer.
- The three methods (RAG, researcher agent, and LLM estimate) used by the agent by percentage. Dishes that are frequently requested yet missing from the RAG database should also be tracked so I can add these recipes to the database for retrieval in the future.
- How often the recommended dish combinations have meets, likely, or fails status.
- Tokens used per request and the time it takes for the agent to generate a recommendation.

## 6. Risks and Limitations

Although the critic layer doubled the cost, I still kept it because I wanted an extra layer to check the results and make sure the generated output is understandable + meets the user goals.

There are a few limitations to this agent. Most important is that I don't exactly know how each restaurant prepares its dishes. Even for the same dish, the nutrition information can be different depending on the restaurant. This is why I provide estimates in ranges and allow users to adjust the portion size in the chat.

Finally, the agent may not understand or translate well some menu items, particularly if they are in another language. The menu picture might also be blurry so the agent cannot read and therefore find a reliable recipe match.  