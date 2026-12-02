import { memo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CodeBlock } from "./CodeBlock.tsx";

export const Markdown = memo(function Markdown({ content }: { content: string }) {
  return (
    <div className="prose-aurora text-[15px] text-zinc-200">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          // Fenced blocks render through <pre><code>; unwrap <pre> so CodeBlock owns the frame.
          pre: ({ children }) => <>{children}</>,
          code: ({ className, children }) => {
            const text = String(children ?? "");
            const match = /language-([\w+#.-]+)/.exec(className ?? "");
            const isBlock = Boolean(match) || text.includes("\n");
            if (!isBlock) return <code>{children}</code>;
            return <CodeBlock language={match?.[1]?.toLowerCase() ?? ""} code={text.replace(/\n$/, "")} />;
          },
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noreferrer noopener">
              {children}
            </a>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
});
