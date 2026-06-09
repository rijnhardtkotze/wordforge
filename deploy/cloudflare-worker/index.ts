/**
 * Cloudflare Worker - Twitter Mention-Reply Bot (Cron Trigger)
 *
 * Orchestrates the mention-reply flow:
 * 1. Reads last_processed_id from KV
 * 2. Fetches new mentions via Twitter API v2
 * 3. For each mention, calls the ML container's /generate endpoint
 * 4. Posts replies via Twitter API v2
 * 5. Writes updated last_processed_id back to KV
 */

export interface Env {
  /** Cloudflare KV namespace for bot state (last_processed_id) */
  BOT_STATE: KVNamespace;
  /** Cloudflare Container service binding for ML inference */
  ML_CONTAINER: Fetcher;
  /** Twitter API credentials (stored as Worker Secrets) */
  TWITTER_API_KEY: string;
  TWITTER_API_SECRET: string;
  TWITTER_ACCESS_TOKEN: string;
  TWITTER_ACCESS_SECRET: string;
  /** The Twitter user ID of the bot account */
  TWITTER_BOT_USER_ID: string;
}

const KV_KEY_LAST_PROCESSED_ID = "last_processed_id";
const TWITTER_API_BASE = "https://api.twitter.com/2";
const MAX_TWEET_LENGTH = 280;

/**
 * Generate an OAuth 1.0a signature and Authorization header for Twitter API v2.
 * Uses HMAC-SHA1 per the OAuth 1.0a spec.
 */
async function generateOAuthHeader(
  method: string,
  url: string,
  params: Record<string, string>,
  env: Env
): Promise<string> {
  const oauthParams: Record<string, string> = {
    oauth_consumer_key: env.TWITTER_API_KEY,
    oauth_nonce: crypto.randomUUID().replace(/-/g, ""),
    oauth_signature_method: "HMAC-SHA1",
    oauth_timestamp: Math.floor(Date.now() / 1000).toString(),
    oauth_token: env.TWITTER_ACCESS_TOKEN,
    oauth_version: "1.0",
  };

  // Combine all params for signature base string
  const allParams = { ...params, ...oauthParams };
  const sortedKeys = Object.keys(allParams).sort();
  const paramString = sortedKeys
    .map((k) => `${encodeURIComponent(k)}=${encodeURIComponent(allParams[k])}`)
    .join("&");

  const baseString = `${method.toUpperCase()}&${encodeURIComponent(url)}&${encodeURIComponent(paramString)}`;
  const signingKey = `${encodeURIComponent(env.TWITTER_API_SECRET)}&${encodeURIComponent(env.TWITTER_ACCESS_SECRET)}`;

  // HMAC-SHA1
  const keyData = new TextEncoder().encode(signingKey);
  const msgData = new TextEncoder().encode(baseString);
  const cryptoKey = await crypto.subtle.importKey("raw", keyData, { name: "HMAC", hash: "SHA-1" }, false, ["sign"]);
  const signature = await crypto.subtle.sign("HMAC", cryptoKey, msgData);
  const signatureBase64 = btoa(String.fromCharCode(...new Uint8Array(signature)));

  oauthParams["oauth_signature"] = signatureBase64;

  const headerString = Object.keys(oauthParams)
    .sort()
    .map((k) => `${encodeURIComponent(k)}="${encodeURIComponent(oauthParams[k])}"`)
    .join(", ");

  return `OAuth ${headerString}`;
}

/**
 * Fetch mentions for the bot user since a given tweet ID.
 */
async function fetchMentions(
  env: Env,
  sinceId: string | null
): Promise<{ mentions: Array<{ id: string; text: string; author_id: string }>; newestId: string | null }> {
  const url = new URL(`${TWITTER_API_BASE}/users/${env.TWITTER_BOT_USER_ID}/mentions`);
  url.searchParams.set("max_results", "100");
  url.searchParams.set("tweet.fields", "author_id,text");
  if (sinceId) {
    url.searchParams.set("since_id", sinceId);
  }

  const params: Record<string, string> = {};
  url.searchParams.forEach((v, k) => {
    params[k] = v;
  });

  const baseUrl = `${TWITTER_API_BASE}/users/${env.TWITTER_BOT_USER_ID}/mentions`;
  const authHeader = await generateOAuthHeader("GET", baseUrl, params, env);

  const response = await fetch(url.toString(), {
    method: "GET",
    headers: {
      Authorization: authHeader,
    },
  });

  if (!response.ok) {
    const errorText = await response.text();
    console.error(`Twitter API error (${response.status}): ${errorText}`);
    return { mentions: [], newestId: null };
  }

  const data = (await response.json()) as {
    data?: Array<{ id: string; text: string; author_id: string }>;
    meta?: { newest_id?: string };
  };

  return {
    mentions: data.data ?? [],
    newestId: data.meta?.newest_id ?? null,
  };
}

/**
 * Look up a user's username by their user ID.
 */
async function getUserUsername(env: Env, userId: string): Promise<string> {
  const url = `${TWITTER_API_BASE}/users/${userId}`;
  const authHeader = await generateOAuthHeader("GET", url, {}, env);

  const response = await fetch(url, {
    method: "GET",
    headers: { Authorization: authHeader },
  });

  if (!response.ok) {
    console.error(`Failed to lookup user ${userId}: ${response.status}`);
    return "user";
  }

  const data = (await response.json()) as { data?: { username?: string } };
  return data.data?.username ?? "user";
}

/**
 * Call the ML container to generate a reply for a given mention.
 */
async function generateReply(env: Env, text: string, authorName: string): Promise<string | null> {
  try {
    const response = await env.ML_CONTAINER.fetch("http://ml-container/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, author_name: authorName, max_len: MAX_TWEET_LENGTH }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      console.error(`ML container error (${response.status}): ${errorText}`);
      return null;
    }

    const data = (await response.json()) as { reply?: string };
    return data.reply ?? null;
  } catch (err) {
    console.error(`Failed to call ML container: ${err}`);
    return null;
  }
}

/**
 * Post a reply tweet via Twitter API v2.
 */
async function postReply(env: Env, text: string, inReplyToId: string): Promise<boolean> {
  const url = `${TWITTER_API_BASE}/tweets`;
  const body = JSON.stringify({
    text,
    reply: { in_reply_to_tweet_id: inReplyToId },
  });

  // For POST with JSON body, OAuth params only (body not included in signature base)
  const authHeader = await generateOAuthHeader("POST", url, {}, env);

  const response = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: authHeader,
      "Content-Type": "application/json",
    },
    body,
  });

  if (!response.ok) {
    const errorText = await response.text();
    console.error(`Failed to post reply (${response.status}): ${errorText}`);
    return false;
  }

  return true;
}

/**
 * Main cron handler: fetch mentions, generate replies, post them, update KV state.
 */
async function handleScheduled(env: Env): Promise<void> {
  // Read last processed ID from KV (null if bootstrapping)
  const lastProcessedId = await env.BOT_STATE.get(KV_KEY_LAST_PROCESSED_ID);
  console.log(`Starting cron run. last_processed_id=${lastProcessedId ?? "null (bootstrap)"}`);

  const { mentions, newestId } = await fetchMentions(env, lastProcessedId);
  console.log(`Fetched ${mentions.length} mentions. newest_id=${newestId}`);

  if (mentions.length === 0) {
    return;
  }

  // Process mentions oldest-first (API returns newest-first)
  const sortedMentions = [...mentions].sort((a, b) => (BigInt(a.id) < BigInt(b.id) ? -1 : 1));

  let latestProcessedId = lastProcessedId;

  for (const mention of sortedMentions) {
    const authorUsername = await getUserUsername(env, mention.author_id);
    console.log(`Processing mention ${mention.id} from @${authorUsername}: "${mention.text}"`);

    const reply = await generateReply(env, mention.text, authorUsername);
    if (!reply) {
      console.error(`Skipping mention ${mention.id}: no reply generated`);
      latestProcessedId = mention.id;
      continue;
    }

    // Truncate if needed
    const truncatedReply = reply.length > MAX_TWEET_LENGTH ? reply.substring(0, MAX_TWEET_LENGTH) : reply;

    const success = await postReply(env, truncatedReply, mention.id);
    if (success) {
      console.log(`Replied to ${mention.id}`);
    } else {
      console.error(`Failed to reply to ${mention.id}`);
    }

    latestProcessedId = mention.id;
  }

  // Persist the latest processed ID to KV
  if (latestProcessedId) {
    await env.BOT_STATE.put(KV_KEY_LAST_PROCESSED_ID, latestProcessedId);
    console.log(`Updated last_processed_id to ${latestProcessedId}`);
  }
}

export default {
  async scheduled(controller: ScheduledController, env: Env, ctx: ExecutionContext): Promise<void> {
    ctx.waitUntil(handleScheduled(env));
  },

  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    // Allow manual trigger via HTTP for testing
    if (request.method === "POST" && new URL(request.url).pathname === "/trigger") {
      ctx.waitUntil(handleScheduled(env));
      return new Response(JSON.stringify({ status: "triggered" }), {
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response("WordForge Twitter Bot Worker", { status: 200 });
  },
};
