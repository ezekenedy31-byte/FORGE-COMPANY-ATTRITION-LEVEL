import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw Object.assign(
      new Error('Gemini API key is not configured. Add GEMINI_API_KEY in Settings > Secrets.'),
      { statusCode: 503 }
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function generateWithRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastErr = err;
      const status = (err as { status?: number })?.status;
      if (attempt < maxRetries && (status === 429 || (status && status >= 500))) {
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, timestamp: new Date().toISOString() });
  });

  app.post('/api/insights/executive', async (req, res) => {
    try {
      const payload = req.body;
      if (!payload || typeof payload !== 'object') {
        res.status(400).json({ error: 'Invalid request payload.' });
        return;
      }

      const ai = getGeminiClient();

      const prompt = [
        'Analyze the following workforce attrition analytics summary for Forge Oil and Gas (headquartered in Calgary, Alberta, Canada) as of snapshot date 1 December 2026.',
        'Provide an executive summary that:',
        '1. Highlights the most important quantitative findings from the filtered slice.',
        '2. Clearly distinguishes statistical association from causation (do not claim observed correlations prove causal effects).',
        '3. Recommends 3 practical, supportive workforce retention strategies (workload balancing, manager coaching, career progression, targeted support) — never punitive actions.',
        '',
        'Workforce Summary Data:',
        JSON.stringify(payload, null, 2),
      ].join('\n');

      const response = await generateWithRetry(() =>
        ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: prompt,
          config: {
            systemInstruction:
              'You are a senior People Analytics & Industrial-Organizational advisor for Forge Oil and Gas in Calgary, Alberta. Keep insights crisp, objective, grounded strictly in the provided figures, and under 220 words total across all fields.',
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                headline: {
                  type: Type.STRING,
                  description: 'One-sentence executive headline summarizing the current retention posture.',
                },
                keyFindings: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: 'Three concise bullet points grounded in the provided metrics, noting association vs causation.',
                },
                retentionRecommendations: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: 'Three supportive, actionable workforce improvement recommendations for leadership.',
                },
                methodologyNote: {
                  type: Type.STRING,
                  description: 'One brief sentence clarifying associative evidence and snapshot boundaries.',
                },
              },
              required: ['headline', 'keyFindings', 'retentionRecommendations', 'methodologyNote'],
            },
          },
        })
      );

      const text = response.text?.trim();
      if (!text) {
        res.status(502).json({ error: 'Empty response received from Gemini model.' });
        return;
      }
      res.json(JSON.parse(text));
    } catch (err: unknown) {
      const statusCode =
        (err as { statusCode?: number; status?: number })?.statusCode ??
        (err as { status?: number })?.status ??
        500;
      const message = err instanceof Error ? err.message : 'Failed to generate executive summary.';
      res.status(statusCode >= 400 && statusCode < 600 ? statusCode : 500).json({ error: message });
    }
  });

  app.post('/api/insights/simulator', async (req, res) => {
    try {
      const payload = req.body;
      if (!payload || typeof payload !== 'object') {
        res.status(400).json({ error: 'Invalid simulation payload.' });
        return;
      }

      const ai = getGeminiClient();

      const prompt = [
        'Explain this hypothetical employee attrition simulation for Forge Oil and Gas in plain, supportive business language.',
        'Important boundaries:',
        '- This is a hypothetical profile for educational demonstration and supportive workforce planning, NOT an assessment of any real identifiable employee.',
        '- Distinguish model associations from guaranteed causal outcomes.',
        '- Do not invent dates or numbers outside the supplied model output.',
        '',
        'Simulation Payload:',
        JSON.stringify(payload, null, 2),
      ].join('\n');

      const response = await generateWithRetry(() =>
        ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: prompt,
          config: {
            systemInstruction:
              'You are a People Analytics advisor translating logistic regression attrition forecasts into clear business prose for HR and operations leaders. Keep the entire response concise (under 200 words total).',
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                summary: {
                  type: Type.STRING,
                  description: 'Two-sentence plain-business-language summary of the 30/60/90-day resignation and retention outlook.',
                },
                driverExplanation: {
                  type: Type.STRING,
                  description: 'Two-sentence explanation of which workplace factors are driving risk or supporting retention.',
                },
                supportiveNextSteps: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: 'Three supportive retention actions leaders could explore for a profile with these characteristics.',
                },
                caveat: {
                  type: Type.STRING,
                  description: 'One-sentence reminder on probabilistic uncertainty and hypothetical-only usage.',
                },
              },
              required: ['summary', 'driverExplanation', 'supportiveNextSteps', 'caveat'],
            },
          },
        })
      );

      const text = response.text?.trim();
      if (!text) {
        res.status(502).json({ error: 'Empty response received from Gemini model.' });
        return;
      }
      res.json(JSON.parse(text));
    } catch (err: unknown) {
      const statusCode =
        (err as { statusCode?: number; status?: number })?.statusCode ??
        (err as { status?: number })?.status ??
        500;
      const message = err instanceof Error ? err.message : 'Failed to explain simulation output.';
      res.status(statusCode >= 400 && statusCode < 600 ? statusCode : 500).json({ error: message });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Forge Workforce Intelligence server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
